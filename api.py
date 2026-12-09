import csv
import io
import json
from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import numpy as np

from config import BASE_DIR, MicrogridConfig, OUTPUT_DIR
from database import (
    ConstraintLog,
    DecisionVariable,
    InferenceRun,
    LatentRegime,
    Observation,
    OptimizationRun,
    PosteriorEstimate,
    SessionLocal,
    init_db,
)
from inference import MicrogridGMMEM, compare_with_sklearn
from optimizer import BESSProbabilisticOptimizer
from simulate import run_24h_simulation, seed_system_and_regimes
from telemetry import generate_regime_dataset

STATIC_DIR = BASE_DIR / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Smart Microgrid Probabilistic BESS Controller", version="1.2.0")
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

cfg = MicrogridConfig()
optimizer = BESSProbabilisticOptimizer(cfg)

init_db()
_X_train, _, _ = generate_regime_dataset(n_samples_per_regime=120, seed=42)
gmm_model = MicrogridGMMEM(n_regimes=cfg.n_regimes, tol=1e-6, seed=42).fit(_X_train)
seed_system_and_regimes(cfg, gmm_model)


class DispatchRequest(BaseModel):
    net_load_kw: float = Field(..., description="Observed net load in kW")
    solar_kw: float = Field(default=0.0, ge=0.0, description="Observed solar PV output in kW")
    tariff_rate: float = Field(..., gt=0.0, description="Time-of-Use tariff in INR/kWh")
    soc_current: float = Field(..., ge=0.0, le=1.0, description="Current battery SoC (0..1)")
    dataset_id: str = Field(default="live_stream")


class DispatchResponse(BaseModel):
    obs_id: int
    opt_run_id: int
    posterior_responsibilities: dict[str, float]
    p_charge_kw: float
    p_discharge_kw: float
    target_soc: float
    expected_cost_inr: float
    solver_status: str


@app.get("/")
def serve_dashboard() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health_check() -> dict:
    comp = compare_with_sklearn(_X_train, gmm_model)
    return {
        "status": "ok",
        "system_id": cfg.system_id,
        "regimes_fitted": cfg.n_regimes,
        "em_log_likelihood": round(comp["em_log_likelihood"], 4),
        "sklearn_abs_diff": comp["abs_ll_diff"],
        "bess_capacity_kwh": cfg.bess_capacity_kwh,
        "max_inverter_kw": cfg.max_inverter_kw,
        "soc_bounds": [cfg.soc_min, cfg.soc_max],
    }


@app.get("/regimes")
def get_fitted_regimes() -> list[dict]:
    with SessionLocal() as db:
        regimes = db.query(LatentRegime).order_by(LatentRegime.regime_id.asc()).all()
        output = []
        for r in regimes:
            mean_vec = json.loads(r.mean_vec_json)
            output.append(
                {
                    "regime_id": r.regime_id,
                    "regime_label": r.regime_label,
                    "prior_weight": round(float(r.prior_weight), 4),
                    "mean_net_load_kw": round(float(mean_vec[0]), 2),
                    "mean_tariff_inr": round(float(mean_vec[1]), 2),
                }
            )
        return output


@app.post("/infer-and-optimize", response_model=DispatchResponse)
def infer_and_optimize(req: DispatchRequest) -> DispatchResponse:
    obs_vec = np.array([[req.net_load_kw, req.tariff_rate]], dtype=float)
    gamma = gmm_model.predict_proba(obs_vec)[0]
    order = gmm_model.ordered_regime_indices()
    gamma_ordered = gamma[order]
    mu_ordered = gmm_model.mu[order]

    opt_res = optimizer.optimize_step(
        gamma_t=gamma_ordered,
        regime_loads=mu_ordered[:, 0],
        regime_tariffs=mu_ordered[:, 1],
        soc_current=req.soc_current,
        net_load_t=req.net_load_kw,
        tariff_t=req.tariff_rate,
    )

    with SessionLocal() as db:
        obs = Observation(
            system_id=cfg.system_id,
            dataset_id=req.dataset_id,
            net_load_kw=req.net_load_kw,
            solar_kw=req.solar_kw,
            tariff_rate=req.tariff_rate,
        )
        db.add(obs)
        db.flush()

        inf_run = InferenceRun(
            model_id="GMM-EM-v1",
            algorithm="EM",
            elbo_log_likelihood=float(gmm_model.log_likelihood_history[-1]),
        )
        db.add(inf_run)
        db.flush()

        for idx_k, label in enumerate(cfg.regime_labels):
            db.add(
                PosteriorEstimate(
                    obs_id=obs.obs_id,
                    regime_id=idx_k + 1,
                    inf_run_id=inf_run.inf_run_id,
                    responsibility=float(gamma_ordered[idx_k]),
                )
            )

        opt_run = OptimizationRun(
            inf_run_id=inf_run.inf_run_id,
            expected_cost_inr=opt_res["expected_cost_inr"],
            solver_status=opt_res["solver_status"],
        )
        db.add(opt_run)
        db.flush()

        db.add(
            DecisionVariable(
                opt_run_id=opt_run.opt_run_id,
                p_charge_kw=opt_res["p_charge_kw"],
                p_discharge_kw=opt_res["p_discharge_kw"],
                target_soc=opt_res["target_soc"],
            )
        )
        db.add(
            ConstraintLog(
                opt_run_id=opt_run.opt_run_id,
                soc_min_bound=cfg.soc_min,
                soc_max_bound=cfg.soc_max,
                inverter_limit_ok=opt_res["inverter_limit_ok"],
            )
        )
        db.commit()
        obs_id = obs.obs_id
        opt_run_id = opt_run.opt_run_id

    resp_map = {
        label: round(float(gamma_ordered[i]), 4)
        for i, label in enumerate(cfg.regime_labels)
    }
    return DispatchResponse(
        obs_id=obs_id,
        opt_run_id=opt_run_id,
        posterior_responsibilities=resp_map,
        p_charge_kw=round(opt_res["p_charge_kw"], 4),
        p_discharge_kw=round(opt_res["p_discharge_kw"], 4),
        target_soc=round(opt_res["target_soc"], 4),
        expected_cost_inr=round(opt_res["expected_cost_inr"], 4),
        solver_status=opt_res["solver_status"],
    )


@app.get("/simulate-24h")
def get_24h_simulation() -> dict:
    sim = run_24h_simulation(cfg, gmm_model)
    return {
        "hours": sim["hours"].tolist(),
        "no_bess_import": np.round(sim["no_bess_import"], 3).tolist(),
        "prob_import": np.round(sim["prob_import"], 3).tolist(),
        "prob_soc_pct": np.round(sim["prob_soc_traj"] * 100.0, 2).tolist(),
        "peak_reduction_pct": sim["peak_reduction_pct"],
        "cost_reduction_pct": sim["cost_reduction_pct"],
        "summary": sim["summary"],
    }


@app.get("/logs/recent")
def get_recent_logs(limit: int = 10) -> list[dict]:
    with SessionLocal() as db:
        rows = (
            db.query(Observation, OptimizationRun, DecisionVariable, ConstraintLog)
            .join(PosteriorEstimate, PosteriorEstimate.obs_id == Observation.obs_id)
            .join(OptimizationRun, OptimizationRun.inf_run_id == PosteriorEstimate.inf_run_id)
            .join(DecisionVariable, DecisionVariable.opt_run_id == OptimizationRun.opt_run_id)
            .join(ConstraintLog, ConstraintLog.opt_run_id == OptimizationRun.opt_run_id)
            .distinct()
            .order_by(Observation.obs_id.desc())
            .limit(limit)
            .all()
        )
        results = []
        for obs, opt_run, dec, const in rows:
            results.append(
                {
                    "obs_id": obs.obs_id,
                    "dataset_id": obs.dataset_id,
                    "net_load_kw": round(obs.net_load_kw, 2),
                    "solar_kw": round(obs.solar_kw, 2),
                    "tariff_rate": round(obs.tariff_rate, 2),
                    "p_charge_kw": round(dec.p_charge_kw, 3),
                    "p_discharge_kw": round(dec.p_discharge_kw, 3),
                    "target_soc_pct": round(dec.target_soc * 100.0, 1),
                    "expected_cost_inr": round(opt_run.expected_cost_inr, 2),
                    "inverter_ok": const.inverter_limit_ok,
                }
            )
        return results


@app.get("/logs/export")
def export_logs_csv() -> StreamingResponse:
    with SessionLocal() as db:
        rows = (
            db.query(Observation, OptimizationRun, DecisionVariable, ConstraintLog)
            .join(PosteriorEstimate, PosteriorEstimate.obs_id == Observation.obs_id)
            .join(OptimizationRun, OptimizationRun.inf_run_id == PosteriorEstimate.inf_run_id)
            .join(DecisionVariable, DecisionVariable.opt_run_id == OptimizationRun.opt_run_id)
            .join(ConstraintLog, ConstraintLog.opt_run_id == OptimizationRun.opt_run_id)
            .distinct()
            .order_by(Observation.obs_id.asc())
            .all()
        )

    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "obs_id",
            "dataset_id",
            "net_load_kw",
            "solar_kw",
            "tariff_rate",
            "p_charge_kw",
            "p_discharge_kw",
            "target_soc",
            "expected_cost_inr",
            "inverter_limit_ok",
        ]
    )
    for obs, opt_run, dec, const in rows:
        writer.writerow(
            [
                obs.obs_id,
                obs.dataset_id,
                round(obs.net_load_kw, 3),
                round(obs.solar_kw, 3),
                round(obs.tariff_rate, 3),
                round(dec.p_charge_kw, 4),
                round(dec.p_discharge_kw, 4),
                round(dec.target_soc, 4),
                round(opt_run.expected_cost_inr, 4),
                const.inverter_limit_ok,
            ]
        )

    buffer.seek(0)
    return StreamingResponse(
        iter([buffer.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=microgrid_audit_logs.csv"},
    )
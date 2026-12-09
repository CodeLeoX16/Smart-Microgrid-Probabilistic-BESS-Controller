import json
import matplotlib.pyplot as plt
import numpy as np

from config import MicrogridConfig, OUTPUT_DIR
from database import LatentRegime, MicrogridSystem, SessionLocal, init_db
from inference import (
    MicrogridGMMEM,
    compare_with_sklearn,
    kmeans_from_scratch,
    metropolis_hastings_posterior,
    variational_elbo_gaussian_posterior,
)
from optimizer import BESSProbabilisticOptimizer, deterministic_point_dispatch
from telemetry import generate_24h_profile, generate_regime_dataset, step_soc


def seed_system_and_regimes(cfg: MicrogridConfig, model: MicrogridGMMEM) -> None:
    init_db()
    order = model.ordered_regime_indices()
    with SessionLocal() as db:
        system = db.get(MicrogridSystem, cfg.system_id)
        if not system:
            db.add(
                MicrogridSystem(
                    system_id=cfg.system_id,
                    bess_capacity_kwh=cfg.bess_capacity_kwh,
                    max_inverter_kw=cfg.max_inverter_kw,
                    eta_ch=cfg.eta_ch,
                    eta_dis=cfg.eta_dis,
                )
            )
        for idx_sorted, orig_k in enumerate(order):
            regime_id = idx_sorted + 1
            existing = db.get(LatentRegime, regime_id)
            payload = {
                "regime_id": regime_id,
                "regime_label": cfg.regime_labels[idx_sorted],
                "prior_weight": float(model.pi[orig_k]),
                "mean_vec_json": json.dumps(model.mu[orig_k].tolist()),
                "cov_json": json.dumps(model.sigma[orig_k].tolist()),
            }
            if existing:
                for k_attr, v_attr in payload.items():
                    setattr(existing, k_attr, v_attr)
            else:
                db.add(LatentRegime(**payload))
        db.commit()


def run_24h_simulation(cfg: MicrogridConfig, model: MicrogridGMMEM) -> dict:
    profile = generate_24h_profile(seed=101)
    net_load = profile["net_load_kw"]
    tariff = profile["tariff_rate"]
    hours = profile["hours"]

    order = model.ordered_regime_indices()
    regime_loads = model.mu[order, 0]
    regime_tariffs = model.mu[order, 1]

    optimizer = BESSProbabilisticOptimizer(cfg)

    no_bess_import = net_load.copy()
    no_bess_cost = float(np.sum(no_bess_import * tariff * cfg.dt_hours))
    no_bess_peak = float(np.max(no_bess_import))

    det_soc = cfg.soc_init
    det_import = np.zeros(24)
    det_soc_traj = np.zeros(24)
    det_cost = 0.0
    det_violations = 0
    for t in range(24):
        p_ch, p_dis = deterministic_point_dispatch(net_load[t], tariff[t], det_soc, cfg)
        imp = max(0.0, float(net_load[t]) + p_ch - p_dis)
        det_import[t] = imp
        det_cost += (imp * float(tariff[t]) + cfg.c_deg_per_kwh * (p_ch + p_dis)) * cfg.dt_hours
        raw_next_soc = det_soc + (cfg.dt_hours / cfg.bess_capacity_kwh) * (
            cfg.eta_ch * p_ch - p_dis / cfg.eta_dis
        )
        if raw_next_soc < cfg.soc_min - 1e-6 or raw_next_soc > cfg.soc_max + 1e-6:
            det_violations += 1
        det_soc = step_soc(det_soc, p_ch, p_dis, cfg)
        det_soc_traj[t] = det_soc

    prob_soc = cfg.soc_init
    prob_import = np.zeros(24)
    prob_soc_traj = np.zeros(24)
    prob_cost = 0.0
    prob_violations = 0

    for t in range(24):
        obs_t = np.array([[net_load[t], tariff[t]]])
        gamma_t = model.predict_proba(obs_t)[0][order]
        res = optimizer.optimize_step(
            gamma_t=gamma_t,
            regime_loads=regime_loads,
            regime_tariffs=regime_tariffs,
            soc_current=prob_soc,
            net_load_t=float(net_load[t]),
            tariff_t=float(tariff[t]),
        )
        p_ch, p_dis = res["p_charge_kw"], res["p_discharge_kw"]
        imp = max(0.0, float(net_load[t]) + p_ch - p_dis)
        prob_import[t] = imp
        prob_cost += (imp * float(tariff[t]) + cfg.c_deg_per_kwh * (p_ch + p_dis)) * cfg.dt_hours
        raw_next_soc = prob_soc + (cfg.dt_hours / cfg.bess_capacity_kwh) * (
            cfg.eta_ch * p_ch - p_dis / cfg.eta_dis
        )
        if raw_next_soc < cfg.soc_min - 1e-6 or raw_next_soc > cfg.soc_max + 1e-6:
            prob_violations += 1
        prob_soc = step_soc(prob_soc, p_ch, p_dis, cfg)
        prob_soc_traj[t] = prob_soc

    prob_peak = float(np.max(prob_import))
    peak_reduction_pct = ((no_bess_peak - prob_peak) / max(no_bess_peak, 1e-9)) * 100.0
    cost_reduction_pct = ((no_bess_cost - prob_cost) / max(no_bess_cost, 1e-9)) * 100.0

    return {
        "hours": hours,
        "no_bess_import": no_bess_import,
        "prob_import": prob_import,
        "prob_soc_traj": prob_soc_traj,
        "peak_reduction_pct": round(peak_reduction_pct, 1),
        "cost_reduction_pct": round(cost_reduction_pct, 1),
        "summary": [
            {
                "strategy": "Baseline Microgrid (No BESS)",
                "peak_kw": round(no_bess_peak, 2),
                "cost_inr": round(float(no_bess_cost), 2),
                "violations": "N/A",
            },
            {
                "strategy": "Deterministic Point-Forecast BESS",
                "peak_kw": round(float(np.max(det_import)), 2),
                "cost_inr": round(float(det_cost), 2),
                "violations": det_violations,
            },
            {
                "strategy": "Proposed Probabilistic GMM-BESS",
                "peak_kw": round(prob_peak, 2),
                "cost_inr": round(float(prob_cost), 2),
                "violations": prob_violations,
            },
        ],
    }


def plot_results(
    X: np.ndarray,
    kmeans_labels: np.ndarray,
    kmeans_inertia: list[float],
    gmm: MicrogridGMMEM,
    sim: dict,
    cfg: MicrogridConfig,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].scatter(X[:, 0], X[:, 1], c=kmeans_labels, cmap="viridis", s=18, alpha=0.8)
    axes[0].set_title("K-Means (Hard Regime Assignment)")
    axes[0].set_xlabel("Net Grid Load (kW)")
    axes[0].set_ylabel("ToU Tariff (INR/kWh)")

    probs = gmm.predict_proba(X)
    axes[1].scatter(X[:, 0], X[:, 1], c=probs, s=18, alpha=0.85)
    axes[1].set_title("GMM-EM (Soft Posterior Responsibilities)")
    axes[1].set_xlabel("Net Grid Load (kW)")
    axes[1].set_ylabel("ToU Tariff (INR/kWh)")

    axes[2].plot(gmm.log_likelihood_history, label="GMM Log-Likelihood", color="tab:orange")
    axes[2].set_title("EM Monotonic Convergence")
    axes[2].set_xlabel("Iteration")
    axes[2].set_ylabel("Log-Likelihood")
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "fig4_1_gmm_convergence.png", dpi=150)
    plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    hours = sim["hours"]
    ax1.plot(hours, sim["no_bess_import"], "--", color="tab:red", label="Grid Import (Without BESS)")
    ax1.plot(hours, sim["prob_import"], "-", color="tab:green", linewidth=2, label="Grid Import (Probabilistic GMM-BESS)")
    ax1.fill_between(
        hours,
        sim["prob_import"],
        sim["no_bess_import"],
        where=(sim["no_bess_import"] >= sim["prob_import"]),
        color="tab:green",
        alpha=0.18,
        label="Peak Shaving & Solar Self-Consumption",
    )
    ax1.set_ylabel("Grid Power (kW)")
    ax1.set_title("24-Hour Smart Microgrid Dispatch & Battery SoC Trajectory")
    ax1.legend(loc="upper left")

    ax2.plot(hours, sim["prob_soc_traj"] * 100.0, "-o", color="tab:blue", markersize=4, label="Battery SoC (%)")
    ax2.axhline(cfg.soc_max * 100.0, linestyle=":", color="gray", label="SoC Safety Bounds (15% - 90%)")
    ax2.axhline(cfg.soc_min * 100.0, linestyle=":", color="gray")
    ax2.set_ylim(0, 105)
    ax2.set_xlabel("Hour of Day (00:00 - 23:00)")
    ax2.set_ylabel("Battery SoC (%)")
    ax2.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "fig4_2_24h_dispatch.png", dpi=150)
    plt.close(fig)


def main() -> None:
    cfg = MicrogridConfig()
    X, _, _ = generate_regime_dataset(n_samples_per_regime=120, seed=42)

    km_labels, _, km_inertia = kmeans_from_scratch(X, n_clusters=cfg.n_regimes, seed=42)
    gmm = MicrogridGMMEM(n_regimes=cfg.n_regimes, max_iter=150, tol=1e-6, seed=42).fit(X)
    seed_system_and_regimes(cfg, gmm)

    comparison = compare_with_sklearn(X, gmm)
    print("=== GMM-EM vs scikit-learn Validation ===")
    print(f"EM Log-Likelihood:      {comparison['em_log_likelihood']:.4f}")
    print(f"sklearn Log-Likelihood: {comparison['sklearn_log_likelihood']:.4f}")
    print(f"Abs Difference:         {comparison['abs_ll_diff']:.2e}")

    vi_res = variational_elbo_gaussian_posterior(X[0], gmm.mu[0], gmm.sigma[0])
    mh_samples = metropolis_hastings_posterior(X[0], gmm.mu[0], gmm.sigma[0])
    print(f"VI Final ELBO: {vi_res['elbo_final']:.4f} | MH Posterior Mean: {np.round(mh_samples.mean(axis=0), 3)}")

    sim = run_24h_simulation(cfg, gmm)
    print("\n=== 24-Hour Microgrid Operating Performance ===")
    for row in sim["summary"]:
        print(row)
    print(
        f"Probabilistic GMM-BESS vs Baseline: Peak Reduction = {sim['peak_reduction_pct']}%, "
        f"Cost Reduction = {sim['cost_reduction_pct']}%"
    )

    plot_results(X, km_labels, km_inertia, gmm, sim, cfg)
    print(f"\nPlots saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
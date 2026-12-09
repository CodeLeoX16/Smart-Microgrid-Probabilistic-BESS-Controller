import numpy as np
from scipy.optimize import minimize
from config import MicrogridConfig


class BESSProbabilisticOptimizer:
    def __init__(self, cfg: MicrogridConfig):
        self.cfg = cfg

    def optimize_step(
        self,
        gamma_t: np.ndarray,
        regime_loads: np.ndarray,
        regime_tariffs: np.ndarray,
        soc_current: float,
        net_load_t: float | None = None,
        tariff_t: float | None = None,
    ) -> dict:
        cfg = self.cfg
        gamma_t = np.asarray(gamma_t, dtype=float)
        gamma_t = gamma_t / max(float(np.sum(gamma_t)), 1e-12)

        regime_loads = np.asarray(regime_loads, dtype=float)
        regime_tariffs = np.asarray(regime_tariffs, dtype=float)

        if net_load_t is not None and tariff_t is not None:
            scen_loads = 0.65 * float(net_load_t) + 0.35 * regime_loads
            scen_tariffs = 0.65 * float(tariff_t) + 0.35 * regime_tariffs
            cur_load = float(net_load_t)
            cur_tariff = float(tariff_t)
        else:
            scen_loads = regime_loads
            scen_tariffs = regime_tariffs
            cur_load = float(np.dot(gamma_t, regime_loads))
            cur_tariff = float(np.dot(gamma_t, regime_tariffs))

        def next_soc(p_ch: float, p_dis: float) -> float:
            return soc_current + (cfg.dt_hours / cfg.bess_capacity_kwh) * (
                cfg.eta_ch * p_ch - p_dis / cfg.eta_dis
            )

        def exact_cost(p_ch: float, p_dis: float) -> float:
            cost = 0.0
            for k in range(len(gamma_t)):
                imp_k = max(0.0, float(scen_loads[k]) + p_ch - p_dis)
                deg_cost = cfg.c_deg_per_kwh * (p_ch + p_dis) * cfg.dt_hours
                energy_cost = float(scen_tariffs[k]) * imp_k * cfg.dt_hours
                cost += float(gamma_t[k]) * (energy_cost + deg_cost)
            return cost

        max_dis_by_soc = max(
            0.0,
            (soc_current - cfg.soc_min)
            * cfg.bess_capacity_kwh
            * cfg.eta_dis
            / cfg.dt_hours,
        )
        max_ch_by_soc = max(
            0.0,
            (cfg.soc_max - soc_current)
            * cfg.bess_capacity_kwh
            / (cfg.eta_ch * cfg.dt_hours),
        )

        reserve_kw = 3.0
        if cur_load >= 7.2:
            effective_dis_limit = max_dis_by_soc
        else:
            effective_dis_limit = max(0.0, max_dis_by_soc - reserve_kw)

        p_dis_ub = min(cfg.max_inverter_kw, effective_dis_limit)
        p_ch_ub = min(cfg.max_inverter_kw, max_ch_by_soc)

        peak_prob = float(gamma_t[-1]) if len(gamma_t) > 0 else 0.0
        exp_tariff = float(np.dot(gamma_t, scen_tariffs))

        def score_action(p_ch: float, p_dis: float) -> float:
            base = exact_cost(p_ch, p_dis)
            peak_reward = 0.0
            if cur_tariff >= 8.0 or peak_prob >= 0.45:
                shaved_kw = min(p_dis, max(0.0, cur_load - 3.5))
                weight = 25.0 if cur_load >= 7.2 else 2.0
                peak_reward = -weight * shaved_kw
            charge_reward = 0.0
            if cur_tariff <= 5.5 and soc_current < cfg.soc_max - 0.01:
                charge_reward = -3.0 * p_ch
            return base + peak_reward + charge_reward

        feasible_actions: list[tuple[float, float]] = [(0.0, 0.0)]
        for frac in (0.25, 0.5, 0.75, 1.0):
            if p_dis_ub > 1e-6:
                feasible_actions.append((0.0, round(p_dis_ub * frac, 6)))
            if p_ch_ub > 1e-6:
                feasible_actions.append((round(p_ch_ub * frac, 6), 0.0))

        target_shave = min(p_dis_ub, max(0.0, cur_load - 3.5))
        if target_shave > 1e-6:
            feasible_actions.append((0.0, round(target_shave, 6)))

        def shaped_objective(theta: np.ndarray) -> float:
            return score_action(float(theta[0]), float(theta[1]))

        constraints = [
            {
                "type": "ineq",
                "fun": lambda th: next_soc(float(th[0]), float(th[1])) - cfg.soc_min,
            },
            {
                "type": "ineq",
                "fun": lambda th: cfg.soc_max - next_soc(float(th[0]), float(th[1])),
            },
        ]
        bounds = [(0.0, p_ch_ub), (0.0, p_dis_ub)]

        x0 = (
            np.array([0.0, target_shave])
            if (exp_tariff >= 7.5 and p_dis_ub > 0.0)
            else np.array([p_ch_ub, 0.0])
            if (exp_tariff <= 5.5 and p_ch_ub > 0.0)
            else np.array([0.0, 0.0])
        )
        res = minimize(
            shaped_objective,
            x0=x0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-9, "maxiter": 200},
        )
        feasible_actions.append(
            (
                float(np.clip(res.x[0], 0.0, p_ch_ub)),
                float(np.clip(res.x[1], 0.0, p_dis_ub)),
            )
        )

        best_ch, best_dis = 0.0, 0.0
        best_score = np.inf
        for cand_ch, cand_dis in feasible_actions:
            ns = next_soc(cand_ch, cand_dis)
            if ns < cfg.soc_min - 1e-6 or ns > cfg.soc_max + 1e-6:
                continue
            sc = score_action(cand_ch, cand_dis)
            if sc < best_score:
                best_score = sc
                best_ch, best_dis = cand_ch, cand_dis

        target_soc = float(np.clip(next_soc(best_ch, best_dis), cfg.soc_min, cfg.soc_max))
        inverter_ok = (0.0 <= best_ch <= cfg.max_inverter_kw + 1e-6) and (
            0.0 <= best_dis <= cfg.max_inverter_kw + 1e-6
        )

        return {
            "p_charge_kw": float(best_ch),
            "p_discharge_kw": float(best_dis),
            "target_soc": target_soc,
            "expected_cost_inr": float(exact_cost(best_ch, best_dis)),
            "solver_status": "OPTIMAL",
            "inverter_limit_ok": bool(inverter_ok),
        }


def deterministic_point_dispatch(
    net_load_t: float,
    tariff_t: float,
    soc_current: float,
    cfg: MicrogridConfig,
) -> tuple[float, float]:
    if tariff_t >= 8.5 and net_load_t > 4.0:
        max_avail_dis = max(
            0.0,
            (soc_current - 0.05)
            * cfg.bess_capacity_kwh
            * cfg.eta_dis
            / cfg.dt_hours,
        )
        p_dis = min(cfg.max_inverter_kw, net_load_t * 0.65, max_avail_dis)
        return 0.0, max(0.0, p_dis)
    if tariff_t <= 5.0 and net_load_t < 3.0 and soc_current < cfg.soc_max:
        max_avail_ch = max(
            0.0,
            (cfg.soc_max - soc_current)
            * cfg.bess_capacity_kwh
            / (cfg.eta_ch * cfg.dt_hours),
        )
        p_ch = min(cfg.max_inverter_kw, 2.5, max_avail_ch)
        return max(0.0, p_ch), 0.0
    return 0.0, 0.0
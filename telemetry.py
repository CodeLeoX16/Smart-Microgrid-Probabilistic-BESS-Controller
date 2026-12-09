from datetime import datetime, timedelta
import numpy as np
from config import MicrogridConfig


def generate_regime_dataset(
    n_samples_per_regime: int = 120, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)

    r0_x = rng.multivariate_normal(
        mean=[1.48, 4.19],
        cov=[[0.45, 0.05], [0.05, 0.25]],
        size=n_samples_per_regime,
    )
    r0_x[:, 0] = np.clip(r0_x[:, 0], 0.1, None)
    r0_solar = np.clip(rng.normal(loc=4.5, scale=0.8, size=n_samples_per_regime), 0.5, None)

    r1_x = rng.multivariate_normal(
        mean=[5.23, 6.78],
        cov=[[0.75, 0.10], [0.10, 0.35]],
        size=n_samples_per_regime,
    )
    r1_x[:, 0] = np.clip(r1_x[:, 0], 0.5, None)
    r1_solar = np.clip(rng.normal(loc=1.8, scale=0.9, size=n_samples_per_regime), 0.0, None)

    r2_x = rng.multivariate_normal(
        mean=[8.51, 9.48],
        cov=[[0.65, 0.08], [0.08, 0.30]],
        size=n_samples_per_regime,
    )
    r2_x[:, 0] = np.clip(r2_x[:, 0], 1.0, None)
    r2_solar = np.clip(rng.normal(loc=0.1, scale=0.15, size=n_samples_per_regime), 0.0, None)

    X = np.vstack([r0_x, r1_x, r2_x])
    solar_kw = np.concatenate([r0_solar, r1_solar, r2_solar])
    true_regimes = np.concatenate(
        [
            np.zeros(n_samples_per_regime, dtype=int),
            np.ones(n_samples_per_regime, dtype=int),
            np.full(n_samples_per_regime, 2, dtype=int),
        ]
    )
    return X, solar_kw, true_regimes


def generate_24h_profile(seed: int = 101) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    hours = np.arange(24)

    solar = np.zeros(24)
    day_mask = (hours >= 7) & (hours <= 17)
    solar[day_mask] = 5.2 * np.sin(np.pi * (hours[day_mask] - 7) / 10.0)
    solar[hours == 12] *= 0.88
    solar += rng.normal(0.0, 0.15, size=24) * day_mask
    solar = np.clip(solar, 0.0, None)

    gross_load = (
        3.2
        + 0.4 * np.sin(2 * np.pi * (hours - 4) / 24.0)
        + 4.5 * np.exp(-0.5 * ((hours - 19.0) / 1.6) ** 2)
        + rng.normal(0.0, 0.12, size=24)
    )
    gross_load = np.clip(gross_load, 1.5, None)
    net_load = np.maximum(0.0, gross_load - solar)

    tariff = np.where(
        (hours >= 17) & (hours <= 21),
        9.6,
        np.where((hours >= 10) & (hours <= 16), 4.5, 6.2),
    )

    timestamps = [
        datetime(2026, 12, 10, 0, 0) + timedelta(hours=int(h)) for h in hours
    ]
    return {
        "hours": hours,
        "timestamps": timestamps,
        "solar_kw": solar,
        "gross_load_kw": gross_load,
        "net_load_kw": net_load,
        "tariff_rate": tariff,
    }


def step_soc(
    soc_current: float, p_ch: float, p_dis: float, cfg: MicrogridConfig
) -> float:
    delta_soc = (cfg.dt_hours / cfg.bess_capacity_kwh) * (
        cfg.eta_ch * p_ch - p_dis / cfg.eta_dis
    )
    return float(np.clip(soc_current + delta_soc, 0.0, 1.0))
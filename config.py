from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DB_URL = f"sqlite:///{BASE_DIR / 'microgrid_opt.db'}"


@dataclass(frozen=True)
class MicrogridConfig:
    system_id: str = "MG-BRAINWARE-01"
    bess_capacity_kwh: float = 20.0
    max_inverter_kw: float = 5.0
    eta_ch: float = 0.95
    eta_dis: float = 0.95
    soc_min: float = 0.15
    soc_max: float = 0.90
    soc_init: float = 0.50
    dt_hours: float = 1.0
    c_deg_per_kwh: float = 0.02
    n_regimes: int = 3
    regime_labels: tuple[str, ...] = (
        "High Solar Surplus",
        "Cloud-Transient Intermittency",
        "Evening Peak Surge",
    )
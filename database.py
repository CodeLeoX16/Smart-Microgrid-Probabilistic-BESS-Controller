from datetime import datetime
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    create_engine,
)
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

from config import DB_URL

Base = declarative_base()


class MicrogridSystem(Base):
    __tablename__ = "microgrid_system"

    system_id = Column(String, primary_key=True)
    bess_capacity_kwh = Column(Float, nullable=False)
    max_inverter_kw = Column(Float, nullable=False)
    eta_ch = Column(Float, nullable=False)
    eta_dis = Column(Float, nullable=False)
    observations = relationship("Observation", back_populates="system")


class Observation(Base):
    __tablename__ = "observation"

    obs_id = Column(Integer, primary_key=True, autoincrement=True)
    system_id = Column(String, ForeignKey("microgrid_system.system_id"), nullable=False)
    dataset_id = Column(String, nullable=False)
    net_load_kw = Column(Float, nullable=False)
    solar_kw = Column(Float, nullable=False)
    tariff_rate = Column(Float, nullable=False)
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False)
    system = relationship("MicrogridSystem", back_populates="observations")
    posteriors = relationship("PosteriorEstimate", back_populates="observation")


class LatentRegime(Base):
    __tablename__ = "latent_regime"

    regime_id = Column(Integer, primary_key=True)
    regime_label = Column(String, nullable=False)
    prior_weight = Column(Float, nullable=False)
    mean_vec_json = Column(String, nullable=False)
    cov_json = Column(String, nullable=False)


class InferenceRun(Base):
    __tablename__ = "inference_run"

    inf_run_id = Column(Integer, primary_key=True, autoincrement=True)
    model_id = Column(String, nullable=False)
    algorithm = Column(String, nullable=False)
    elbo_log_likelihood = Column(Float, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class PosteriorEstimate(Base):
    __tablename__ = "posterior_estimate"

    est_id = Column(Integer, primary_key=True, autoincrement=True)
    obs_id = Column(Integer, ForeignKey("observation.obs_id"), nullable=False)
    regime_id = Column(Integer, ForeignKey("latent_regime.regime_id"), nullable=False)
    inf_run_id = Column(Integer, ForeignKey("inference_run.inf_run_id"), nullable=False)
    responsibility = Column(Float, nullable=False)
    observation = relationship("Observation", back_populates="posteriors")


class OptimizationRun(Base):
    __tablename__ = "optimization_run"

    opt_run_id = Column(Integer, primary_key=True, autoincrement=True)
    inf_run_id = Column(Integer, ForeignKey("inference_run.inf_run_id"), nullable=False)
    expected_cost_inr = Column(Float, nullable=False)
    solver_status = Column(String, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class DecisionVariable(Base):
    __tablename__ = "decision_variable"

    dec_id = Column(Integer, primary_key=True, autoincrement=True)
    opt_run_id = Column(Integer, ForeignKey("optimization_run.opt_run_id"), nullable=False)
    p_charge_kw = Column(Float, nullable=False)
    p_discharge_kw = Column(Float, nullable=False)
    target_soc = Column(Float, nullable=False)


class ConstraintLog(Base):
    __tablename__ = "constraint_log"

    const_id = Column(Integer, primary_key=True, autoincrement=True)
    opt_run_id = Column(Integer, ForeignKey("optimization_run.opt_run_id"), nullable=False)
    soc_min_bound = Column(Float, nullable=False)
    soc_max_bound = Column(Float, nullable=False)
    inverter_limit_ok = Column(Boolean, nullable=False)


engine = create_engine(DB_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db() -> None:
    Base.metadata.create_all(bind=engine)
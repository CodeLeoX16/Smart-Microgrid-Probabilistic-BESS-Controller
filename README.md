# ⚡ Smart Microgrid Probabilistic BESS Controller

### Probabilistic System Optimization Using Latent Variables: Application to Smart Microgrid Battery Optimization

<p align="center">
  <strong>An End-to-End Probabilistic Modeling & Stochastic Control Framework for Smart Microgrids</strong>
</p>

<p align="center">
  <a href="https://smart-microgrid-probabilistic-bess.onrender.com/">
    <img src="https://img.shields.io/badge/🚀_Live_Demo-Open_Dashboard-10B981?style=for-the-badge" alt="Live Demo"/>
  </a>
  <a href="https://github.com/CodeLeoX16/Smart-Microgrid-Probabilistic-BESS-Controller">
    <img src="https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github" alt="GitHub"/>
  </a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?style=flat&logo=fastapi&logoColor=white"/>
  <img src="https://img.shields.io/badge/SQLite-Database-003B57?style=flat&logo=sqlite&logoColor=white"/>
  <img src="https://img.shields.io/badge/Scikit--Learn-ML-F7931E?style=flat&logo=scikitlearn&logoColor=white"/>
  <img src="https://img.shields.io/badge/NumPy-Scientific_Computing-013243?style=flat&logo=numpy&logoColor=white"/>
  <img src="https://img.shields.io/badge/SciPy-Optimization-8CAAE6?style=flat"/>
  <img src="https://img.shields.io/badge/Status-Deployed-success?style=flat"/>
</p>

---

## 🌐 Live Application

**Try the interactive Smart Microgrid BESS Control Dashboard:**

### [🚀 Open Live Dashboard](https://smart-microgrid-probabilistic-bess.onrender.com/)

The application provides an interactive interface for:
- Monitoring microgrid telemetry and battery operating conditions.
- Inferring hidden operating regimes using probabilistic modeling.
- Generating optimal Battery Energy Storage System (BESS) setpoints.
- Running 24-hour closed-loop simulation benchmarks.
- Monitoring system decisions and constraint compliance.
- Viewing historical logs and exporting audit data as CSV.

---

## 📌 1. Project Overview

In real-world smart microgrids, smart meters and SCADA sensors expose observable electrical telemetry such as:

- Net electrical load demand.
- Solar Photovoltaic (PV) generation.
- Dynamic Time-of-Use (ToU) electricity tariffs.
- Battery State-of-Charge (SoC).

However, the underlying physical and behavioral factors governing microgrid operation are not directly observable.

These hidden operating conditions can be represented using **latent variables**.

This project introduces a probabilistic modeling and stochastic optimization framework that identifies hidden operating regimes and uses their posterior probabilities to optimize battery charging and discharging decisions.

The system implements a complete **four-layer closed-loop architecture**, combining probabilistic inference, constrained optimization, relational data management, and real-time API-based control.

### Core Objectives

1. Model uncertain microgrid operating conditions using latent variables.
2. Implement Gaussian Mixture Model (GMM) inference using the Expectation-Maximization algorithm from scratch.
3. Compare probabilistic clustering with K-Means and scikit-learn implementations.
4. Optimize BESS dispatch using posterior-weighted expected operating costs.
5. Enforce physical battery constraints and inverter power limits.
6. Build an interactive monitoring dashboard and FastAPI microservice.
7. Evaluate the proposed controller against deterministic and no-storage baselines.

---

## 🏗️ 2. System Architecture

The project is organized into four interconnected layers.

```mermaid
flowchart TD
    A["Smart Meter / SCADA Telemetry"]
    B["Layer 1: Data & Telemetry Ingestion"]
    C["SQLite Relational Database"]
    D["Layer 2: Probabilistic Inference"]
    E["GMM-EM / K-Means / VI / MCMC"]
    F["Posterior Regime Probabilities"]
    G["Layer 3: Stochastic Optimization"]
    H["Constrained BESS Dispatch"]
    I["Layer 4: FastAPI Control & Monitoring"]
    J["Interactive Web Dashboard"]
    K["Audit Logs / CSV Export"]
    L["Updated Battery SoC"]
    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H
    H --> I
    I --> J
    I --> K
    H --> L
    L --> B
```

### Layer 1: Data & Telemetry Ingestion

**Files:** `telemetry.py`, `database.py`

Responsible for generating, ingesting, and storing microgrid telemetry.

Key functionalities:
- Multi-regime synthetic telemetry generation.
- 24-hour load and solar generation profiles.
- Dynamic electricity tariff modeling.
- Battery SoC tracking.
- Normalized relational database schema.
- SQLite persistence using SQLAlchemy ORM.

### Layer 2: Probabilistic Modeling & Inference

**File:** `inference.py`

Implements probabilistic inference techniques to identify hidden microgrid operating regimes.

Implemented methods:

| Algorithm | Purpose |
|---|---|
| K-Means | Hard-clustering baseline |
| GMM-EM | Probabilistic latent-regime inference |
| Variational Inference | ELBO-based approximate inference |
| Metropolis-Hastings MCMC | Posterior sampling |
| Scikit-learn GMM | Independent validation |

The GMM implementation is developed from first principles using:
- Multivariate Gaussian probability density functions.
- Log-sum-exp numerical stabilization.
- Expectation-Maximization iterations.
- Covariance regularization.
- Posterior responsibility estimation.

### Layer 3: Stochastic Optimization

**File:** `optimizer.py`

Uses posterior regime probabilities to determine optimal battery charging and discharging decisions.

The optimization engine:
- Minimizes posterior-weighted expected operating costs.
- Uses constrained numerical optimization with SLSQP.
- Enforces battery SoC safety limits.
- Respects inverter charging and discharging ratings.
- Compares probabilistic dispatch with deterministic baseline controllers.

### Layer 4: Serving, Control & Monitoring

**Files:** `api.py`, `static/index.html`

Provides a FastAPI microservice and interactive web dashboard.

Features:
- REST API for inference and optimization.
- Live BESS setpoint generation.
- 24-hour closed-loop simulation.
- System health and latent-regime monitoring.
- Relational audit logging.
- Historical observation and decision tracking.
- CSV audit-trail export.
- Interactive dark-mode glassmorphic dashboard.

---

## 🧮 3. Mathematical Formulation

### 3.1 Latent Variable Modeling

Let the observed telemetry at time \(t\) be:

\[
x_t =
\begin{bmatrix}
P_{\text{net load},t}\\
\lambda_{\text{tariff},t}
\end{bmatrix}
\in \mathbb{R}^{2}
\]

The system assumes three latent operating regimes:

\[
z_t \in \{1,2,3\}
\]

These represent:

1. High Solar Surplus
2. Cloud-Transient Intermittency
3. Evening Peak Surge

### 3.2 Gaussian Mixture Model

The probability distribution of the observed telemetry is modeled as:

\[
p(x_t)=
\sum_{k=1}^{K}
\pi_k
\mathcal{N}(x_t\mid\mu_k,\Sigma_k)
\]

Where:

- \(K=3\): Number of latent regimes.
- \(\pi_k\): Mixture component weight.
- \(\mu_k\): Mean vector of regime \(k\).
- \(\Sigma_k\): Covariance matrix of regime \(k\).

### 3.3 Posterior Responsibility Estimation

Using Bayes' theorem, the EM algorithm estimates the probability that an observation belongs to each latent regime:

\[
\gamma_{tk} =
\frac{
\pi_k\mathcal{N}(x_t\mid\mu_k,\Sigma_k)
}{
\sum_{j=1}^{K}
\pi_j\mathcal{N}(x_t\mid\mu_j,\Sigma_j)
}
\]

The posterior responsibility vector is:

\[
\gamma_t =
[\gamma_{t1},\gamma_{t2},\gamma_{t3}]
\]

These probabilities represent uncertainty over the current operating regime.

### 3.4 Expected-Cost BESS Optimization

The controller minimizes posterior-weighted expected operating costs:

\[
\min_{P_{\text{ch},t},P_{\text{dis},t}}
\sum_{k=1}^{K}\gamma_{tk}
\left[
\lambda_k
\max(0,L_{\text{net},k}
+P_{\text{ch},t}
-P_{\text{dis},t})\Delta t
+
c_{\text{deg}}
(P_{\text{ch},t}+P_{\text{dis},t})\Delta t
\right]
\]

Where:

- \(P_{\text{ch},t}\): Battery charging power.
- \(P_{\text{dis},t}\): Battery discharging power.
- \(\lambda_k\): Electricity tariff associated with regime \(k\).
- \(L_{\text{net},k}\): Net load under regime \(k\).
- \(c_{\text{deg}}\): Battery degradation cost coefficient.
- \(\Delta t\): Time interval.

### 3.5 Battery Constraints

**SoC State Transition:**

\[
SoC_{t+1}=SoC_t+
\frac{\Delta t}{E_{\text{cap}}}
\left(
\eta_{\text{ch}}P_{\text{ch},t}
-\frac{P_{\text{dis},t}}{\eta_{\text{dis}}}
\right)
\]

**Energy Safety Bounds:**

\[
0.15\leq SoC_{t+1}\leq 0.90
\]

**Inverter Power Constraints:**

\[
0\leq P_{\text{ch},t}\leq5.0\text{ kW}
\]

\[
0\leq P_{\text{dis},t}\leq5.0\text{ kW}
\]

These constraints ensure that the optimization respects the physical operating limits of the battery system.

---

## 📂 4. Repository Structure

```text
microgrid_probabilistic_opt/
│
├── requirements.txt
│
├── config.py                  # Hardware specifications and system configuration
├── database.py                # SQLAlchemy ORM and relational database schema
├── telemetry.py               # Telemetry generation and ingestion
├── inference.py               # K-Means, GMM-EM, VI, MCMC and sklearn validation
├── optimizer.py                # Constrained expected-cost BESS optimization
├── simulate.py                 # Training, validation and 24-hour simulation
├── api.py                      # FastAPI REST API and dashboard serving
│
├── static/
│   └── index.html              # Interactive microgrid control dashboard
│
└── outputs/
    ├── fig4_1_gmm_convergence.png
    └── fig4_2_24h_dispatch.png
```

---

## 🛠️ 5. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Backend Framework | FastAPI |
| Machine Learning | NumPy, SciPy, Scikit-learn |
| Probabilistic Modeling | GMM, EM, VI, MCMC |
| Numerical Optimization | SciPy SLSQP |
| Database | SQLite |
| ORM | SQLAlchemy |
| Data Visualization | Matplotlib |
| Frontend | HTML, CSS, JavaScript |
| API Documentation | Swagger / OpenAPI |
| Deployment | Render |
| Version Control | Git & GitHub |

---

## ⚙️ 6. Installation & Quick Start

### Prerequisites

- Python 3.10 or higher.
- Git.
- pip package manager.

### Step 1: Clone the Repository

```bash
git clone https://github.com/CodeLeoX16/Smart-Microgrid-Probabilistic-BESS-Controller.git

cd Smart-Microgrid-Probabilistic-BESS-Controller
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

**Windows CMD:**

```cmd
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run Offline Training & Simulation

```bash
python simulate.py
```

This executes the end-to-end simulation workflow:

1. Initializes the SQLite database.
2. Generates 360 synthetic telemetry observations.
3. Fits the GMM-EM probabilistic model.
4. Validates log-likelihood against scikit-learn.
5. Executes the 24-hour closed-loop BESS simulation.
6. Benchmarks probabilistic and deterministic controllers.
7. Generates convergence and dispatch visualizations.

Generated figures:

```text
outputs/
├── fig4_1_gmm_convergence.png
└── fig4_2_24h_dispatch.png
```

### Step 5: Launch the FastAPI Service

```bash
uvicorn api:app --reload
```

Open the following URLs:

| Resource | URL |
|---|---|
| Local Dashboard | http://127.0.0.1:8000 |
| Swagger API Docs | http://127.0.0.1:8000/docs |
| Health Check | http://127.0.0.1:8000/health |

---

## 🔌 7. API Documentation

The FastAPI service exposes the following REST endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Serves the interactive dashboard |
| GET | `/health` | Returns system health and model validation information |
| GET | `/regimes` | Returns latent operating regimes and model parameters |
| POST | `/infer-and-optimize` | Performs probabilistic inference and generates BESS setpoints |
| GET | `/simulate-24h` | Executes the 24-hour closed-loop benchmark |
| GET | `/logs/recent?limit=10` | Retrieves recent observations and control decisions |
| GET | `/logs/export` | Exports the audit trail as CSV |

### Sample API Request

**Endpoint:**

```http
POST /infer-and-optimize
```

**Request Body:**

```json
{
  "net_load_kw": 7.4,
  "solar_kw": 0.2,
  "tariff_rate": 9.6,
  "soc_current": 0.72,
  "dataset_id": "peak_test"
}
```

**Example cURL Request:**

```bash
curl -X POST "http://127.0.0.1:8000/infer-and-optimize" \
-H "Content-Type: application/json" \
-d '{
  "net_load_kw": 7.4,
  "solar_kw": 0.2,
  "tariff_rate": 9.6,
  "soc_current": 0.72,
  "dataset_id": "peak_test"
}'
```

The endpoint processes the incoming telemetry, estimates posterior latent-regime probabilities, computes optimized battery setpoints, and records the control decision in the database.

---

## 📊 8. Experimental Validation & Results

The proposed probabilistic controller is evaluated against two baseline strategies over a 24-hour closed-loop simulation.

### Experimental Configuration

| Parameter | Value |
|---|---:|
| Battery Energy Capacity | 20 kWh |
| Maximum Inverter Power | 5 kW |
| Charging Efficiency | 0.95 |
| Discharging Efficiency | 0.95 |
| Minimum SoC | 15% |
| Maximum SoC | 90% |
| Simulation Duration | 24 Hours |
| Telemetry Observations | 360 |
| Number of Latent Regimes | 3 |

### Controller Performance Comparison

| Performance Metric | No BESS | Deterministic BESS | Probabilistic GMM-BESS |
|---|---:|---:|---:|
| Peak Grid Import | 7.60 kW | 4.65 kW | 6.88 kW |
| Daily Operating Cost | ₹516.95 | ₹400.29 | ₹471.37 |
| SoC Safety Violations | 0 | 4 | 0 |

### Key Findings

**1. GMM-EM Validation**

The from-scratch GMM-EM implementation achieves close agreement with `sklearn.mixture.GaussianMixture`.

- Absolute log-likelihood difference: \(3.79\times10^{-6}\)
- Validation tolerance: \(10^{-5}\)

**2. Operating Cost Reduction**

Compared with the no-BESS baseline, the probabilistic controller achieves:

- Daily cost reduction of approximately 8.8%.
- Peak grid import reduction of approximately 9.5%.
- Zero SoC safety violations.

**3. Constraint Compliance**

The deterministic point-forecast controller achieves a lower daily cost in this experiment but experiences four SoC safety violations.

The proposed probabilistic controller maintains compliance with the specified SoC safety bounds throughout the reported simulation.

### Experimental Conclusion

The results demonstrate the value of incorporating latent operating-regime uncertainty into battery dispatch decisions.

Although the deterministic baseline achieves a lower simulated operating cost, the proposed probabilistic controller provides a safer operating strategy in the reported experiment, with zero SoC safety violations.

---

## 📈 9. Generated Visualizations

The offline simulation generates two primary research figures.

| Figure | Description |
|---|---|
| `fig4_1_gmm_convergence.png` | GMM-EM log-likelihood convergence |
| `fig4_2_24h_dispatch.png` | 24-hour BESS dispatch and controller comparison |

The visualizations help evaluate probabilistic model convergence, battery behavior, and differences between dispatch strategies.

---

## 🎯 10. Key Engineering Highlights

- **From-Scratch Machine Learning:** Implemented multivariate GMM-EM rather than relying exclusively on prebuilt clustering APIs.
- **Numerical Stability:** Used log-sum-exp calculations and covariance regularization.
- **Probabilistic Decision Making:** Used posterior responsibilities instead of relying on a single hard-assigned operating regime.
- **Constrained Optimization:** Applied SLSQP to solve the expected-cost BESS dispatch problem.
- **Closed-Loop Simulation:** Incorporated battery SoC updates into subsequent control decisions.
- **Model Validation:** Compared the custom GMM implementation against scikit-learn.
- **Backend Engineering:** Built REST endpoints using FastAPI.
- **Database Design:** Used SQLAlchemy ORM with a relational SQLite database.
- **Monitoring & Auditability:** Maintained historical observations and control decisions with CSV export.
- **Interactive Dashboard:** Built a web-based control and monitoring interface.

---

## 🔮 11. Future Scope

Potential directions for extending this research include:

- Integration with real smart-meter and SCADA telemetry.
- Real-time solar generation and electricity tariff forecasting.
- Bayesian non-parametric models for automatically discovering the number of operating regimes.
- Reinforcement learning for adaptive battery dispatch.
- Model predictive control (MPC) for multi-step optimization.
- Cloud-based database and persistent production storage.
- Multi-battery and distributed microgrid optimization.
- Integration with physical BESS hardware and IoT communication protocols.

---

## 👨‍💻 12. Author

**Somnath Bhunia**

B.Tech – Computer Science and Engineering (Data Science)  
Brainware University, Kolkata, West Bengal, India.

**Academic Project:** Probabilistic System Optimization Using Latent Variables: Application to Smart Microgrid Battery Optimization.

### Connect & Explore

- **GitHub:** [@CodeLeoX16](https://github.com/CodeLeoX16)
- **Project Repository:** [Smart Microgrid Probabilistic BESS Controller](https://github.com/CodeLeoX16/Smart-Microgrid-Probabilistic-BESS-Controller)
- **Live Application:** [Open Smart Microgrid Dashboard](https://smart-microgrid-probabilistic-bess.onrender.com/)

---

<p align="center">
  <strong>Built with Python, Probabilistic Machine Learning & Stochastic Optimization.</strong>
</p>

<p align="center">
  ⭐ If you find this project interesting, consider giving the repository a star!
</p>

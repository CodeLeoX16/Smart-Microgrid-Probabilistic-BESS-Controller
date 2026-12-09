Probabilistic System Optimization Using Latent Variables: Application to Smart Microgrid Battery Optimization

An end-to-end probabilistic modeling and stochastic control framework for smart microgrids, developed in partial fulfillment of the Bachelor of Technology in Computer Science and Engineering (AI-ML) at Brainware University.

1. Overview

In real-world smart microgrids, smart meters and SCADA sensors only expose surface-level electrical telemetry—such as net load demand, solar photovoltaic (PV) generation, and Time-of-Use (ToU) tariffs—while the true physical and behavioral drivers governing grid dynamics remain hidden.

This project formalizes those hidden operating regimes as discrete latent variables $z \in \{1, \dots, K\}$ and implements a complete four-layer closed-loop pipeline:

Data & Telemetry Ingestion Layer (telemetry.py, database.py): Ingests net load, solar PV output, dynamic ToU tariffs, and Battery Energy Storage System (BESS) State-of-Charge (SoC) into a normalized SQLite relational schema.

Probabilistic Modeling & Inference Layer (inference.py): Implements the Expectation-Maximization (EM) algorithm from first principles for a multivariate Gaussian Mixture Model (GMM) with log-sum-exp numerical stability and covariance regularization ($\epsilon I = 10^{-6}I$), validated against scikit-learn. Also includes K-Means hard clustering, Variational Inference (ELBO maximization via reparameterization), and Metropolis-Hastings MCMC posterior sampling.

Stochastic Optimization Layer (optimizer.py): Solves a constrained expected-cost BESS dispatch problem weighted by soft posterior regime responsibilities $\gamma_{ik} = p(z_i = k \mid x_i)$ subject to physical SoC safety bounds and inverter power limits.

Serving, Control & Monitoring Layer (api.py, static/index.html): Exposes a FastAPI microservice and interactive web dashboard for live setpoint inference, 24-hour closed-loop simulation, relational audit logging, and CSV export.

2. Mathematical Formulation

Given observed telemetry $x_t = [P_{\text{net\_load}, t},\, \lambda_{\text{tariff}, t}]^T \in \mathbb{R}^2$, the GMM-EM inference engine computes posterior responsibilities across $K = 3$ latent operating regimes (High Solar Surplus, Cloud-Transient Intermittency, and Evening Peak Surge):

$$\gamma_{tk} = \frac{\pi_k \, \mathcal{N}(x_t \mid \mu_k, \Sigma_k)}{\sum_{j=1}^{K} \pi_j \, \mathcal{N}(x_t \mid \mu_j, \Sigma_j)}$$

Using the inferred posterior vector $\gamma_t = [\gamma_{t1}, \dots, \gamma_{tK}]$, the BESS controller solves the constrained expected-cost minimization problem:

$$\min_{P_{\text{ch}, t},\, P_{\text{dis}, t}} \sum_{k=1}^{K} \gamma_{tk} \Big[ \lambda_k \cdot \max\big(0, L_{\text{net}, k} + P_{\text{ch}, t} - P_{\text{dis}, t}\big)\Delta t + c_{\text{deg}}(P_{\text{ch}, t} + P_{\text{dis}, t})\Delta t \Big]$$

Subject to physical battery constraints:

SoC State Transition: $\text{SoC}_{t+1} = \text{SoC}_t + \frac{\Delta t}{E_{\text{cap}}}\left(\eta_{\text{ch}} P_{\text{ch}, t} - \frac{P_{\text{dis}, t}}{\eta_{\text{dis}}}\right)$

Energy Safety Bounds: $0.15 \le \text{SoC}_{t+1} \le 0.90$

Inverter Power Ratings: $0 \le P_{\text{ch}, t},\, P_{\text{dis}, t} \le 5.0\text{ kW}$

3. Repository Structure

microgrid_probabilistic_opt/
├── requirements.txt             # Python dependencies
├── config.py                    # Microgrid hardware specs, SoC bounds & database URL
├── database.py                  # SQLAlchemy ORM models matching the 8-table ERD
├── telemetry.py                 # Multi-regime telemetry generator & 24-hour load/solar profile
├── inference.py                 # From-scratch K-Means, GMM-EM, VI (ELBO), MCMC & sklearn check
├── optimizer.py                 # Constrained expected-cost BESS optimizer & deterministic baseline
├── simulate.py                  # End-to-end training, validation, 24h benchmark & Matplotlib plots
├── api.py                       # FastAPI REST endpoints, SQLite audit logging & CSV export
├── static/
│   └── index.html               # Interactive mint-green web control dashboard
└── outputs/                     # Generated convergence and 24-hour dispatch figures


4. Installation & Quick Start

Prerequisites

Python 3.10 or higher

Setup Steps

Create and activate a virtual environment:

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate


Install required packages:

pip install -r requirements.txt


Run the offline training, validation, and 24-hour simulation:

python simulate.py


This initializes microgrid_opt.db, fits the GMM-EM model on 360 telemetry observations, verifies exact log-likelihood parity against scikit-learn, prints the 24-hour operating comparison, and saves two figures inside outputs/:

outputs/fig4_1_gmm_convergence.png

outputs/fig4_2_24h_dispatch.png

Launch the FastAPI control service and web dashboard:

uvicorn api:app --reload


Open http://127.0.0.1:8000 in your browser to access the interactive control dashboard (or http://127.0.0.1:8000/docs for Swagger API documentation).

5. API Endpoints

Method

Endpoint

Description

GET

/

Serves the interactive Smart Microgrid BESS Controller dashboard

GET

/health

Returns system configuration, fitted log-likelihood, and scikit-learn parity check

GET

/regimes

Lists fitted latent operating regimes, prior weights ($\pi_k$), and centroids ($\mu_k$)

POST

/infer-and-optimize

Infers posterior regime probabilities $\gamma_t$, computes optimal $P_{\text{ch}}, P_{\text{dis}}$, and logs to SQLite

GET

/simulate-24h

Runs and returns the 24-hour closed-loop benchmark comparison

GET

/logs/recent?limit=10

Fetches recent closed-loop observations, decisions, and constraint checks

GET

/logs/export

Downloads the complete audit trail as microgrid_audit_logs.csv

Sample Request (POST /infer-and-optimize)

curl -X POST "http://127.0.0.1:8000/infer-and-optimize" \
  -H "Content-Type: application/json" \
  -d '{
    "net_load_kw": 7.4,
    "solar_kw": 0.2,
    "tariff_rate": 9.6,
    "soc_current": 0.72,
    "dataset_id": "peak_test"
  }'


6. Experimental Validation Summary

GMM-EM vs. scikit-learn Parity: Converged total log-likelihood matches sklearn.mixture.GaussianMixture within $< 10^{-5}$ absolute difference (3.79e-06).

24-Hour Closed-Loop Dispatch (20 kWh / 5 kW BESS, $\eta = 0.95$, SoC bounds $15\%\text{–}90\%$):

Baseline Microgrid (No BESS): 7.60 kW peak import | INR 516.95 daily cost

Deterministic Point-Forecast BESS: 4.65 kW peak import | INR 400.29 daily cost | 4 SoC safety violations

Proposed Probabilistic GMM-BESS: 6.88 kW peak import (-9.5%) | INR 471.37 daily cost (-8.8%) | 0 SoC safety violations (100% compliant)

7. Authors

Somnath Bhunia

Department of Computer Science and Engineering (Data Science), Brainware University, Kolkata.

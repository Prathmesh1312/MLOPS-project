# End-Semester Review Presentation Content (9 Slides)
**Project:** CloudMLOps Studio — Plug-and-Play Multi-Project CI/CD/CT Platform

---

## Slide 1: Title Slide
**Title:** CloudMLOps Studio: Plug-and-Play Multi-Project CI/CD/CT Platform
**Subtitle:** End-to-End Automated Machine Learning Operations & Cloud Microservices Architecture
- **Domain:** Cloud Computing & MLOps (Continuous Integration, Continuous Deployment, Continuous Training)
- **Tech Stack:** Python 3.11, FastAPI, scikit-learn, MLflow, DVC, Docker Compose, Nginx, GitHub Actions
- **Core Goal:** Provide a modular, multi-project MLOps platform that automates data versioning, model training, dual-mode serving, drift detection, and zero-downtime retraining.

---

## Slide 2: Problem Statement & Motivation
**Why Traditional ML Deployments Fail in Production:**
- **Single-Project Coupling:** Most ML pipelines are hardcoded for one dataset and cannot be reused across multiple projects without rewriting code.
- **Manual Versioning Gaps:** Models and training datasets often fall out of sync, making rollbacks and reproducibility difficult.
- **Data & Concept Drift:** Production data distributions shift over time, silently degrading model accuracy.
- **Downtime During Updates:** Replacing a live model or container often causes dropped requests.

**Our Solution:**
- A **Plug-and-Play MLOps Platform** supporting multiple ML projects from a single control plane with **Centralized Model & Data Versioning**, **Dual-Mode CD Serving**, and **Automated Drift-Triggered CT**.

---

## Slide 3: High-Level System Architecture (6-Container Microservices)
**Containerized Cloud Stack (`docker-compose.yml`):**
1. **`mlops-control-plane` (Port 8000):** Web UI Dashboard, Project Manager, Workflow Graph & Centralized Model Registry.
2. **`mlops-serving-blue` (Port 8001):** Primary CD Serving Container (Dynamic & Ensemble Output).
3. **`mlops-serving-green` (Port 8002):** Standby/Active CD Serving Container for Zero-Downtime Blue-Green switching.
4. **`mlops-drift-ct-worker` (Port 8003):** Statistical Drift Detector (KS-Test + PSI) & Continuous Training worker.
5. **`mlops-mlflow-server` (Port 5000):** MLflow Experiment Tracking & Run Comparison UI (`sqlite:///mlflow.db`).
6. **`mlops-nginx-gateway` (Port 8080):** Nginx Reverse Proxy & Blue-Green Load Balancer (`nginx/nginx.conf`).

**Security & Reliability:** Multi-stage `Dockerfile` (`python:3.11-slim-bookworm`), non-root `appuser`, and container `HEALTHCHECK` probes (`/health/live`, `/health/ready`).

---

## Slide 4: Plug-and-Play Multi-Project & Data Versioning (`CI` Stage 1)
**Multi-Project Capability (`src/data/dataset.py`):**
- **Built-in Templates:** `house_price` (Real Estate), `student_score` (Education), `cloud_cost` (FinOps).
- **Dynamic Project Initialization (`POST /projects/init`):** Users can create a custom ML project by specifying feature names and target column, or remove projects (`DELETE /projects/{project_id}`).

**Automated Data Quality & Versioning (`src/data/validator.py`):**
- **Schema & Bounds Gate:** Validates required columns, checks for `NaN`/`inf`, and enforces domain min/max bounds before training.
- **Data Lineage:** Computes a **SHA-256 hash** on every dataset snapshot (`data-v1.0`, `data-v2.0`, ...) stored in `data_versions.json` alongside **DVC (`dvc.yaml`)**.

---

## Slide 5: Interpretable ML Models & Centralized Model Registry (`CI` Stage 2)
**Simple, Interpretable Estimators (`src/models/ensemble.py`):**
- Trains 4 base models + 1 ensemble per project:
  - `LinearRegression` (Standardized linear baseline)
  - `DecisionTree` (CART rules, `max_depth=6`)
  - `RandomForest` (Bagging ensemble, 80 trees)
  - `GradientBoosting` (Sequential residual boosting, 80 trees)
  - `VotingEnsemble` (Weighted consensus across all 4 base models)
- **Quality Gate:** Evaluates holdout RMSE, MAE, $R^2$, and MAPE; promotes only if $R^2 \ge 0.70$.

**Centralized Model Registry (`src/models/train.py` & `models/central_registry.json`):**
- Logs all runs to **MLflow** and stores versioned artifacts (`models/registry/<project>_v<N>.joblib`) linked to their exact `data_version` SHA-256 hash.
- Supports **1-click Zero-Downtime Version Rollback** (`POST /registry/activate`).

---

## Slide 6: Dual-Mode Continuous Deployment (CD) Serving
**Two Ways of Serving (`POST /predict` & `PlugAndPlayModelBundle`):**
1. **Dynamic Output Mode (`serving_mode="dynamic"`):**
   - Routes inference at runtime to the best single estimator based on policy:
     - `best_accuracy` (lowest validation RMSE / highest $R^2$)
     - `fastest_latency` (`LinearRegression`)
     - `interpretable_tree` (`DecisionTree`)
2. **Ensemble Output Mode (`serving_mode="ensemble"`):**
   - Runs all 4 base models and aggregates via `VotingEnsemble`.
   - Returns individual sub-model votes, **95% confidence interval**, and **agreement score (%)**.
3. **Side-by-Side Mode (`serving_mode="both"`):** Compares Dynamic vs. Ensemble outputs in real time.

---

## Slide 7: Drift Monitoring & Automated Continuous Training (CT)
**Statistical Drift Detection (`src/monitoring/drift.py`):**
- Compares live production feature distributions against reference baselines using:
  - **Two-Sample Kolmogorov-Smirnov (KS) Test** ($p < 0.01$)
  - **Population Stability Index (PSI)** ($\text{PSI} \ge 0.20$)
- Triggers drift alert when $\ge 30\%$ of features exceed thresholds.

**Closed-Loop Automated CT (`src/monitoring/webhook.py`):**
1. Dispatches `repository_dispatch` webhook (`data_drift_detected`) to GitHub Actions (`.github/workflows/ct.yml`).
2. Merges drifted production batch & snapshots a new dataset version (e.g., `data-v2.0`).
3. Retrains all 5 models, registers `v2.0` in the Centralized Registry, and performs **atomic thread-safe hot-reload** (`threading.RLock()`) with zero downtime.

---

## Slide 8: Control Plane UI, Workflow Viewer & Observability
**Light-Theme Web Dashboard (`app/static/index.html`):**
- **Interactive Workflow DAG Viewer (`GET /workflow/graph`):** Visualizes all 6 connected CI/CD/CT stages with live status badges, durations, and a click-to-inspect stage panel.
- **Uncluttered Design:** Secondary explanations tucked inside accessible `i` info toggletips; 5 focused tabs (*CD Serving*, *Centralized Registry*, *Projects Workspace*, *Drift & Auto-CT*, *Container Services*).

**Cloud Observability & CI/CD Automation:**
- **Prometheus Metrics (`/metrics`):** Exposes request counts, p95/avg latency, max PSI, drift flag, active model version, and $R^2$.
- **Telemetry Stream:** Logs every inference request to `logs/production_telemetry.jsonl`.
- **GitHub Actions:** `ci.yml` (test + Docker build), `cd.yml` (GHCR push + Blue-Green EC2 deploy), `ct.yml` (drift retrain).

---

## Slide 9: Verification Results & Conclusion
**Automated Verification (`pytest -v`):**
- **13 / 13 Unit & Integration Tests Passed:**
  - Data generation, custom project initialization, SHA-256 versioning & bounds validation
  - Candidate model training, Centralized Registry promotion & version rollback
  - Dual-Mode CD Serving (Dynamic & Ensemble outputs)
  - KS/PSI drift detection, telemetry logging, health probes & Workflow DAG API

**Key Takeaways:**
- Successfully built a **production-style, plug-and-play MLOps platform** combining Cloud Microservices (Docker + Nginx), Reproducible Versioning (DVC + SHA-256 + MLflow), Dual-Mode CD Serving, and Self-Healing Continuous Training (CT).

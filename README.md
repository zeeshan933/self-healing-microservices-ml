# Proactive ML-Driven Self-Healing for Containerized Multi-Runtime Microservices

Reproducible Docker Compose testbed, strictly causal telemetry pipeline, ML early-warning & fault-diagnosis models, and hardened proactive self-healing guardrail accompanying:

> **Proactive Machine-Learning-Driven Self-Healing for Containerized Multi-Runtime Microservices Using Strictly Causal Telemetry and Guardrailed Remediation**  
> **Authors:** Muhammad Zeeshan, Dr. Tariq Mahmood  
> Department of Artificial Intelligence, School of Artificial Intelligence, University of Management and Technology (UMT), Lahore, Pakistan

---

## Pre-Built Docker Hub Images

All 6 custom containers are published under [`hub.docker.com/u/muhammadzeeshan933`](https://hub.docker.com/u/muhammadzeeshan933):

| Service | Docker Hub Image | Resource Limits | Port | Role |
| --- | --- | :---: | :---: | --- |
| **Guardrail** | [`muhammadzeeshan933/selfheal-guardrail:latest`](https://hub.docker.com/r/muhammadzeeshan933/selfheal-guardrail) | `0.5 vCPU`, `512 MB` | — | Autonomous 5 s ML guardrail daemon (Random Forest + LightGBM) |
| **Python App** | [`muhammadzeeshan933/selfheal-app-python:latest`](https://hub.docker.com/r/muhammadzeeshan933/selfheal-app-python) | `0.5 vCPU`, `256 MB` | `8000` | Python 3.12 FastAPI/Uvicorn target microservice |
| **Node.js App** | [`muhammadzeeshan933/selfheal-app-node:latest`](https://hub.docker.com/r/muhammadzeeshan933/selfheal-app-node) | `0.5 vCPU`, `256 MB` | `3000` | Node.js 20 Express target microservice |
| **PHP App** | [`muhammadzeeshan933/selfheal-app-php:latest`](https://hub.docker.com/r/muhammadzeeshan933/selfheal-app-php) | `0.5 vCPU`, `256 MB` | `8081 -> 8080` | PHP 8.3 CLI target microservice |
| **Prometheus** | [`muhammadzeeshan933/selfheal-prometheus:latest`](https://hub.docker.com/r/muhammadzeeshan933/selfheal-prometheus) | `0.5 vCPU`, `256 MB` | `9090` | Pre-configured 5 s `cAdvisor` metrics scraper |
| **Locust** | [`muhammadzeeshan933/selfheal-locust:latest`](https://hub.docker.com/r/muhammadzeeshan933/selfheal-locust) | `0.5 vCPU`, `256 MB` | — | Headless HTTP workload generator (`6` users, spawn `2/s`) |
| **cAdvisor** | `ghcr.io/google/cadvisor:v0.61.1` | `0.5 vCPU`, `256 MB` | `8080` | Upstream container cgroup telemetry collector |

---

## Quick Start (Pull Pre-Built Images)

### 1. Clone the repository
```bash
git clone https://github.com/zeeshan933/self-healing-microservices-ml.git
cd self-healing-microservices-ml
```

### 2. Start the full stack
**Option A — One-command interactive setup (creates `.env` from `.env.example`, pulls images, starts stack):**
```bash
chmod +x setup.sh
./setup.sh --pull
```

**Option B — Direct Docker Compose:**
```bash
cp .env.example .env
mkdir -p logs
docker compose pull
docker compose up -d
```

*(To build locally from the included Dockerfiles instead of pulling from Docker Hub, run `./setup.sh` or `docker compose up -d --build`.)*

### 3. Monitor & Verify
```bash
docker compose ps
docker compose logs -f guardrail
curl http://localhost:8000/health   # app-python
curl http://localhost:3000/health   # app-node
curl http://localhost:8081/health   # app-php
```
- **Prometheus UI:** `http://localhost:9090/targets`
- **cAdvisor UI:** `http://localhost:8080/docker/`

---

## Fault-Injection Endpoints

All three target services (`app-node:3000`, `app-python:8000`, `app-php:8081`) expose identical health, work, and fault APIs:

```bash
# Memory leak (allocates & retains N MB/s until cgroup OOM)
curl -X POST "http://localhost:8000/fault/memory-leak?mb_per_sec=4.0"

# CPU busy loop (ramped CPU saturation)
curl -X POST "http://localhost:8000/fault/cpu-loop?intensity=4.0"

# HTTP 5xx error spike (target 500 error fraction on /work)
curl -X POST "http://localhost:8000/fault/error-spike?rate=0.75"

# Inspect or stop active fault
curl "http://localhost:8000/fault/status"
curl -X POST "http://localhost:8000/fault/stop"
```

---

## Guardrail Safety Controls

Configured in [`scripts/guardrail_config.json`](scripts/guardrail_config.json) and executed every `5 s` inside `selfheal-guardrail`:

- **103 Strictly Causal Features:** 9 container metrics + 3 HTTP log metrics + 3 runtime indicators + 72 causal rolling (`15 / 30 / 60 s` mean, std, max) + 16 causal delta (`15 / 30 s`) features.
- **Warm-Up Gate:** `14` buffered ticks (`70 s`) under load before inference begins (resets on restart).
- **2-Tick Confirmation:** `2` consecutive positive predictions (`10 s`) above threshold (`0.17` on Linux `models/`, `0.11` on Windows `models_win/`).
- **Cooldown & Retry Escalation:** `120 s` per-container cooldown; halts automatic restarts and marks `"needs manual attention"` after `3` restarts within `30 minutes`.
- **Audit Logging & Alerts:** Writes every post-warm-up tick to `logs/guardrail_ticks.csv` and events to `logs/guardrail_alerts.log`, with optional SMTP email alerts configured via `.env` (see [`.env.example`](.env.example)).

---

## Key Evaluation Results

- **Dataset:** 110 controlled 10-minute runs (`13,200` five-second rows), `100` validated (`OK`) runs (`8,014` pre-failure/normal rows, `H = 60 s`), `10` excluded `php_cpu_loop` (`CHECK`) runs.
- **Balanced 5-Fold Nested-Threshold CV (`results/extra_v2/`):**
  - `LogReg_Balanced`: **0.948 PR-AUC**, **0.981 ROC-AUC**, **0.911 F1**, **70/70** faults detected, **50.6 s** median warning lead time, **0.00 FP/h**, **0/70** pre-fault alarms.
  - `RandomForest`: **0.937 PR-AUC**, **0.975 ROC-AUC**, **0.900 F1**, **70/70** detected, **49.8 s** median lead, **0.00 FP/h** (`3/70` pre-fault alarms).
  - Static-threshold baselines warn only **19.5 s** (conservative, `46/70`) and **24.7 s** (sensitive, `68/70`) ahead; standalone `IsolationForest` yields **6.60 FP/h**.
- **Multi-Class Fault Diagnosis (`LGBMClassifier`):** **98.41% accuracy**, **0.923 macro-F1** on the held-out test set.
- **Offline Held-Out MTTR (`14` fault, `6` normal runs):** `14/14` outages prevented, `58.0 s` median lead, `15.8 s` proactive vs. `78.1 s` reactive TTR.
- **60-Run Matched-Index Live Closed-Loop Validation (`results/live_validation.csv`, Python & Node.js):**
  - **25/25 (100%)** live outages prevented, **0/25 OOM kills** (vs. **10/25** under reactive recovery, Fisher exact $p = 1.1 \times 10^{-5}$), **0/35** false restarts during the warm-up-gated protocol.
  - Median live TTR reduced by **76.4%** (`77.07 s -> 18.22 s`; 95% bootstrap CI `68.6–81.5%`; matched-index Wilcoxon $p = 3.0 \times 10^{-8}$, unpaired Mann–Whitney $p = 7.1 \times 10^{-10}$).

---

## Repository Structure

```text
.
├── docker-compose.yml          # Full 7-service stack pulling muhammadzeeshan933/selfheal-*:latest
├── setup.sh                    # One-command setup (--pull for Docker Hub, or local build)
├── .env.example                # Safe environment variable template (never commit real .env)
├── apps/                       # Node.js 20, Python 3.12, and PHP 8.3 microservice sources & Dockerfiles
├── prometheus/                 # Prometheus v2.55.1 Dockerfile & 5 s cAdvisor scrape config
├── locust/                     # Locust 2.32.6 Dockerfile & headless locustfile.py
├── guardrail/                  # Guardrail container Dockerfile, entrypoint.sh & pinned requirements
├── scripts/                    # Experiment runner, dataset prep, training, guardrail, live validation & CV
├── models/                     # Linux serialized models (scikit-learn 1.10.0, used by guardrail image)
├── models_win/                 # Windows retrained models (scikit-learn 1.6.1)
└── results/                    # Held-out, 5-fold nested CV (extra_v2), ablations/LOSO/LOFO (extra) & live CSVs
```

---

## Contact & Links
- **Muhammad Zeeshan** — `zeeshankhalid9337426@gmail.com` · [mzeeshan.online](https://mzeeshan.online) · [Docker Hub](https://hub.docker.com/u/muhammadzeeshan933) · [Kaggle](https://www.kaggle.com/muhammadzeeshan2001)
- **Dr. Tariq Mahmood** — `tariq_mahmood@umt.edu.pk` (Assistant Professor, School of Artificial Intelligence, UMT Lahore)

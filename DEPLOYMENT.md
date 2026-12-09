# Deployment Guide: GitHub Container Registry (GHCR) + Render Free Tier

This project deploys as a **single free Render web service** backed by a public **GitHub Container Registry (GHCR)** Docker image (`ghcr.io/hariom9951/end-to-end-customer-churn-prediction:latest`). No paid cloud services, hosted databases, or DockerHub credentials are required.

---

## 1. Architecture Summary for Free-Tier Deployment

- **Compute Limits:** Designed for Render Free Web Service (`512 MB RAM`, `0.1 CPU`).
- **Single Container Serving Both Frontend & API:** FastAPI serves the responsive HTML5/CSS3/Plotly.js dashboard at `/` and REST endpoints at `/predict`, `/predict/batch`, `/health`, `/model-info`, `/api/analytics`, and `/docs`.
- **Separated Environments:**
  - `requirements-prod.txt` installs only `fastapi`, `uvicorn`, `pydantic`, `numpy`, `pandas`, `scikit-learn`, `joblib`, `pyyaml`, and `python-dotenv`.
  - Heavy analytical/training libraries (`xgboost`, `optuna`, `shap`, `mlflow`, `matplotlib`, `seaborn`, `statsmodels`, `pandera`, `jupyter`, `streamlit`) are excluded from the production Docker image.
- **Read-Only Packaged Artifacts:** The container embeds `models/churn_pipeline.joblib`, `models/threshold_config.json`, `models/model_metadata.json`, `models/explainer_baseline.json`, and `reports/analytics_bundle.json`. No persistent disk or external database is needed.

---

## 2. Step 1 — Publish the Docker Image to GHCR

1. Push your verified changes to the `main` branch of `Hariom9951/End-to-End-Customer-Churn-Prediction`.
2. GitHub Actions (`.github/workflows/test.yml`) automatically runs:
   - `ruff check` + `pytest tests/ -v`
   - Artifact existence checks
   - `linux/amd64` Docker build + smoke tests under `--memory=512m --cpus=0.1`
   - Login to `ghcr.io` using GitHub's built-in `GITHUB_TOKEN` (`packages: write`)
   - Push tags `ghcr.io/hariom9951/end-to-end-customer-churn-prediction:latest` and `:sha-<commit>`

### Make the GHCR Package Public (Required Once After Initial Push)

GHCR packages default to **Private** on first push, which prevents Render Free Tier from pulling them anonymously.

1. Open your GitHub profile -> **Packages** tab (or navigate to `https://github.com/Hariom9951?tab=packages`).
2. Click **`end-to-end-customer-churn-prediction`**.
3. Open **Package settings** (bottom right).
4. Scroll to **Danger Zone** -> **Change visibility** -> select **Public** and confirm.

---

## 3. Step 2 — Deploy on Render (Free Web Service)

### Option A: Manual Setup via Render's "Existing Image" (Recommended)

1. Sign in to [Render](https://dashboard.render.com/) and click **New +** -> **Web Service**.
2. Choose **Deploy an existing image from a registry**.
3. Enter the public Image URL:
   ```text
   ghcr.io/hariom9951/end-to-end-customer-churn-prediction:latest
   ```
4. Configure the service settings:
   - **Name:** `telco-churn-prediction`
   - **Region:** Nearest region (e.g., Singapore / Oregon / Frankfurt)
   - **Instance Type:** **Free** (`512 MB RAM`, `0.1 CPU`)
5. Under **Advanced**, set:
   - **Health Check Path:** `/health`
   - **Environment Variables:**
     - `PORT` = `10000`
     - `LOG_LEVEL` = `INFO`
     - `OMP_NUM_THREADS` = `1`
     - `OPENBLAS_NUM_THREADS` = `1`
     - `MKL_NUM_THREADS` = `1`
     - `NUMEXPR_NUM_THREADS` = `1`
6. Click **Create Web Service**.

### Option B: Render Blueprint (`render.yaml`)

The repository includes a valid [`render.yaml`](render.yaml) blueprint pointing to `ghcr.io/hariom9951/end-to-end-customer-churn-prediction:latest` with `plan: free`, `healthCheckPath: /health`, and all thread-limiting variables preconfigured.

---

## 4. Step 3 — Enable Automatic Redeployment via Webhook (Optional)

Render image-backed services do **not** automatically redeploy when `:latest` is overwritten on GHCR. To automate redeploys after CI passes and pushes:

1. In your Render Web Service -> **Settings** -> **Deploy Hook**, copy your **Deploy Hook URL**.
2. In your GitHub repository -> **Settings** -> **Secrets and variables** -> **Actions** -> **New repository secret**:
   - **Name:** `RENDER_DEPLOY_HOOK_URL`
   - **Value:** *(paste your Render Deploy Hook URL)*
3. Future pushes to `main` will automatically trigger Render with the verified image digest (`?imgDigest=<sha256>`) only after tests, container smoke tests, and GHCR push succeed. The workflow never prints the secret URL.
4. If `RENDER_DEPLOY_HOOK_URL` is not configured, the workflow cleanly skips the webhook step, and you can click **Manual Deploy** -> **Deploy latest image** in the Render dashboard.

---

## 5. Cold Starts & Free-Tier Behavior

- Render free web services automatically spin down after ~15 minutes of inactivity.
- The first request after sleep triggers a cold start that typically takes **15–40 seconds** while Render spins up the container.
- The frontend dashboard displays a cold-start waiting notice automatically if `/api/analytics` or `/predict` takes longer than ~2 seconds.
- Do **not** add artificial cron pings or keep-alive loops to circumvent free-tier sleeping.

---

## 6. Post-Deployment Verification Checklist

Once Render reports **Live**, verify every endpoint against your Render URL (`https://<your-service>.onrender.com`):

```bash
curl -sf https://<your-service>.onrender.com/health
curl -sf https://<your-service>.onrender.com/model-info
curl -sf https://<your-service>.onrender.com/api/analytics | head -c 300
curl -sf -X POST https://<your-service>.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{"gender":"Female","SeniorCitizen":0,"Partner":"No","Dependents":"No","tenure":3,"PhoneService":"Yes","MultipleLines":"No","InternetService":"Fiber optic","OnlineSecurity":"No","OnlineBackup":"No","DeviceProtection":"No","TechSupport":"No","StreamingTV":"Yes","StreamingMovies":"Yes","Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Electronic check","MonthlyCharges":89.5,"TotalCharges":268.5}'
```

Then open `https://<your-service>.onrender.com/` and `https://<your-service>.onrender.com/docs` in a browser on desktop and mobile.

---

## 7. Manual Model Retraining Workflow

To avoid burning CI minutes on Optuna/XGBoost tuning for ordinary UI or documentation edits, model retraining is isolated in `.github/workflows/train.yml` (`workflow_dispatch`):
1. Go to GitHub **Actions** -> **Manual Model Retraining & Artifact Refresh**.
2. Click **Run workflow** (optionally check `commit_artifacts` to commit refreshed `models/` and `reports/` back to the branch).

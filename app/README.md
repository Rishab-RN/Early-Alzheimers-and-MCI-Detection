# Dashboard

Local, offline web app: upload a T1 MRI and get P(CN), P(MCI), P(AD) from the frozen 9-model ensemble (`models/final_mc.json`), a continuum position, an Integrated Gradients / Grad-CAM map and a review flag, plus pages for model performance, explainability, reliability and data.

## Run

```powershell
.\run_dashboard.bat
```

Opens http://127.0.0.1:8000 (localhost only, no outbound calls). The prebuilt frontend is in `app/web/dist`, so Node is only needed if you change the UI.

## Architecture

- `app/server.py`: FastAPI. Read-only over `results/` (column specs in `results/CONTRACT.md`). Scan analysis runs `src/analyze_scan.py` in `.venv-gpu` as a background job under `data/app_jobs/`.
- `app/web/`: React + Vite + TypeScript + Tailwind v4, Plotly.js charts, NiiVue MRI viewer.

## Review flag

A prediction is marked "refer for review" when the ensemble's predictive entropy is above 1.030 nats, the 80th percentile on ADNI validation (`results/calibration/final_mc_entropy_ref.json`). Entropy was the best error detector in the evaluation; the pre-registered ADRS score was at chance, so it is still computed but not used for the flag.

## Example scans (optional)

Add `data/app_examples.json` to show one-click examples on the Analyse page. Entries whose file is missing are hidden.

```json
[{"id": "ex1", "label": "Example 1", "truth": "CN", "age": 70, "sex": "F", "path": "data/preprocessed/adni/<scan>.nii.gz"}]
```

## Rebuild the frontend

```powershell
cd app\web
npm install
npm run build
```

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0b1020,45:4f46e5,100:f59e0b&height=210&section=header&text=Early%20Alzheimer's%20and%20MCI%20Detection&fontSize=40&fontColor=ffffff&fontAlignY=36&desc=Cross-cohort%20robust%20%C2%B7%20explainable%20%C2%B7%203D%20deep%20learning%20on%20structural%20MRI&descSize=16&descAlignY=58&animation=fadeIn" width="100%"/>

<a href="#-quick-start"><img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=18&duration=2800&pause=900&color=818CF8&center=true&vCenter=true&width=820&lines=3D+CNNs+on+T1-weighted+brain+MRI;Trained+on+ADNI+%E2%86%92+tested+zero-shot+on+OASIS-3;CN+vs+MCI+vs+AD+with+one+ordinal+ensemble;Integrated+Gradients+%2B+Grad-CAM+explanations;Upload+a+scan+%E2%86%92+stage+%2B+explanation+%2B+review+flag" alt="Typing SVG"/></a>

<p>
<img src="https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white"/>
<img src="https://img.shields.io/badge/PyTorch-2.11%20%C2%B7%20CUDA%2012.8-EE4C2C?logo=pytorch&logoColor=white"/>
<img src="https://img.shields.io/badge/MONAI-1.6-00A98F"/>
<img src="https://img.shields.io/badge/FastAPI-dashboard-009688?logo=fastapi&logoColor=white"/>
<img src="https://img.shields.io/badge/React-Vite%20%C2%B7%20Tailwind-61DAFB?logo=react&logoColor=black"/>
<img src="https://img.shields.io/badge/runs-100%25%20offline-10b981"/>
<img src="https://img.shields.io/badge/status-results%20final-10b981"/>
</p>

<img src="docs/assets/brain_attribution.gif" width="300" alt="Group-mean Integrated Gradients attribution sweeping through the brain"/>

<sub><i>Group-mean Integrated Gradients for CN vs AD (ADNI test set) on the MNI152 template: the model concentrates on the medial temporal lobe.</i></sub>

</div>

---

## ✨ What this project does

Most Alzheimer's MRI classifiers report one accuracy on one dataset. This project trains **one 3-class model (CN vs MCI vs AD)** on ADNI and asks the harder questions on an independent cohort:

| | Question | How |
|---|---|---|
| 🧠 | **Can a 3D CNN place a T1 MRI on the CN → MCI → AD continuum?** | Ordinal 3D CNNs (ResNet from scratch, MedicalNet transfer learning, dual-stream brain + hippocampus), a 9-model calibrated ensemble, vs a simple ANN (MLP), age-only and hippocampal-volume baselines |
| 🌍 | **Does it still work on a different cohort?** | Trained on **ADNI** (3,142 subjects), evaluated **zero-shot** on **OASIS-3** (1,334 subjects), plus BN-adapt / TENT reported separately |
| 🏷️ | **How much of the change comes from how patients are labelled?** | The same frozen model scored under clinical, CDR and amyloid labels; label-migration matrices and a Shapley split of the cross-cohort change (N1) |
| 📈 | **One disease-stage score?** | The ordinal head gives a continuum score, tested zero-shot on MCI → AD conversion and against CDR-SB / MMSE (N2) |
| 🔍 | **Is it looking at the right anatomy, in both cohorts?** | Per-class Integrated Gradients + Grad-CAM over 112 Harvard-Oxford regions, cross-cohort agreement, deletion faithfulness and cascading-randomisation sanity tests (N3) |
| 🛡️ | **Can it tell when a prediction should not be trusted?** | Pre-registered ADRS vs softmax confidence, entropy, MC dropout, ensemble spread, feature Mahalanobis; selective prediction (N4) |

All of it is wrapped in a **local web app**: drop in a NIfTI MRI and get P(CN), P(MCI), P(AD), a continuum position, a 3D explanation map and a review flag.

---

## 🏗️ Pipeline

```mermaid
flowchart LR
    A[Raw T1 MRI<br/>NIfTI] --> B[N4 bias<br/>correction]
    B --> C[HD-BET<br/>skull strip]
    C --> D[Affine to<br/>MNI152 2009c]
    D --> E[2 mm brain crop<br/>+ 1 mm hippocampal patches]
    E --> F[9 ordinal 3D CNNs<br/>ResNet · MedicalNet · dual-stream]
    F --> G[Per-member temperature<br/>+ class-balance offsets]
    G --> H((P CN / MCI / AD<br/>+ continuum score))
    F --> I[Integrated Gradients<br/>+ Grad-CAM]
    I --> J[112 ROI profile]
    G --> K{Entropy<br/>review flag}
    style H fill:#4f46e5,color:#fff,stroke:#4f46e5
    style K fill:#f59e0b,color:#000,stroke:#f59e0b
```

**Protocol:**
- One scan per subject; subject-level splits (train 2,200 / val 471 / test 471) with leakage checks.
- OASIS-3 is a locked external test set: the final model was frozen in [`docs/PROTOCOL.md`](docs/PROTOCOL.md) (with git hash) before any 3-class external evaluation.
- Temperatures, class-balance offsets and every threshold come from ADNI validation only.
- MMSE, CDR and ADAS define labels and are never model inputs.
- 2,000-sample bootstrap 95% CIs; every decision is logged in [`docs/DECISIONS.md`](docs/DECISIONS.md).

---

## 📊 Results

Final model: `final_mc`, 9 ordinal members (3D ResNet, MedicalNet, dual-stream × 3 seeds), frozen 2026-12-12. External headline uses **CDR labels** (OASIS-3 has only 37 clinically diagnosed MCI subjects).

<div align="center"><img src="docs/assets/model_comparison_mc.png" width="92%" alt="Macro AUROC by model, ADNI vs OASIS-3"/></div>

| Model | ADNI test macro AUROC | ADNI bal. acc. | **OASIS-3 macro AUROC** (zero-shot, CDR) | OASIS-3 bal. acc. |
|---|:-:|:-:|:-:|:-:|
| Age only | 0.566 | 0.427 | 0.618 | 0.438 |
| Hippocampal volume + age | 0.693 | 0.501 | 0.714 | 0.533 |
| MLP (simple ANN) | 0.703 | 0.545 | 0.720 | 0.539 |
| 3D ResNet, softmax head | 0.768 | 0.633 | 0.782 | 0.590 |
| MedicalNet (transfer learning) | 0.779 | 0.614 | 0.779 | 0.579 |
| Dual-stream (brain + hippocampus) | 0.782 | 0.639 | 0.787 | 0.590 |
| 3D ResNet (from scratch) | 0.790 | 0.615 | 0.808 | 0.565 |
| **Final ensemble** | **0.799** (0.769–0.830) | **0.651** | **0.807** (0.784–0.829) | **0.592** |
| Final + TENT (test-time adaptation) | – | – | 0.840 | 0.584 |
| MRI + age/sex/APOE ε4/education fusion | 0.791 | 0.603 | 0.767 | 0.656 |

Pairwise AUROCs from the same 3-class model (ADNI / OASIS-3): **CN vs AD 0.969 / 0.943**, CN vs MCI 0.772 / 0.821, MCI vs AD 0.838 / 0.755. OASIS-3 under clinical labels: 0.823; amyloid-confirmed: 0.832.

**Key findings**

- 🌍 **No external drop:** the frozen ensemble scores 0.807 on OASIS-3, the same as on the ADNI test set, ahead of every baseline.
- 🏷️ **N1, labels matter:** 104 of 174 OASIS-3 subjects with a clinical AD diagnosis are MCI under CDR labels. 39% of external errors sit on the CN/MCI boundary and 38% on the MCI/AD boundary. In the Shapley split of the ADNI → OASIS-3 change, only the age/sex term has a CI that excludes 0.
- 📈 **N2, one continuum score:** it separates MCI patients who convert to AD within 36 months at AUROC 0.792 (ADNI test, 32/120 converters; 0.811 on val + test) vs 0.732 for hippocampal volume, and tracks CDR-SB at ρ = 0.65 (ADNI) / 0.58 (OASIS-3).
- 🔍 **N3, stable explanations:** per-class region profiles agree between ADNI and OASIS-3 at Spearman ρ 0.990–0.999 and stay ρ ≥ 0.98 after adaptation; similarity collapses under cascading weight randomisation (0.97 → −0.2), as a faithful explanation should.
- 🛡️ **N4, honest negative result:** the pre-registered ADRS is at chance for error detection (AUROC 0.466 on OASIS-3), while predictive entropy reaches 0.822. Referring the 20% least confident scans raises accuracy from 0.681 to 0.811. The app's review flag therefore uses entropy.
- ➕ Transfer learning (MedicalNet) and clinical-variable fusion did not improve external macro AUROC; both are reported as they are.

<details>
<summary><b>📈 More figures</b></summary>
<br/>
<div align="center">
<img src="docs/assets/roc_ovr_final_mc.png" width="45%"/> <img src="docs/assets/label_migration_mc.png" width="45%"/><br/>
<img src="docs/assets/shapley_shift_mc.png" width="45%"/> <img src="docs/assets/continuum_score_mc.png" width="45%"/><br/>
<img src="docs/assets/stage_roi_profiles_mc.png" width="45%"/> <img src="docs/assets/reliability_mc_mc.png" width="45%"/>
</div>
</details>

<details>
<summary><b>📁 Everything in <code>results/</code></b></summary>

| File / folder | Contents |
|---|---|
| `metrics.csv` | Accuracy, balanced accuracy, macro and per-class precision / recall / F1 / AUROC, quadratic κ and ECE with bootstrap CIs, per run × cohort × label definition × subset |
| `tables_mc/` | Main results, per-class results, model comparisons (DeLong / bootstrap, Holm), dataset counts, compute cost |
| `curves/`, `confusion/`, `training_curves/` | ROC curves, 3×3 confusion matrices, per-epoch loss / accuracy / AUROC |
| `label_migration_mc.csv`, `shift_mc.csv`, `error_anatomy_mc.csv` | N1: label migration, Shapley shift decomposition, where errors sit |
| `continuum_mc.csv`, `continuum_scores_mc.csv` | N2: conversion AUROC, CDR-SB / MMSE correlations, anonymous score distributions |
| `xai_stats_mc.csv`, `roi_attribution/`, `maps/` | N3: cross-cohort agreement, faithfulness, randomisation test, ROI profiles, group-mean NIfTI maps |
| `reliability_mc.csv`, `risk_coverage/` | N4: error-detection AUROC, AURC, accuracy at 80/90% coverage |
| `calibration/` | ADRS reference and entropy cutoff (aggregate statistics only) |
| `figures_mc/` | All 3-class figures |

Column specs are in [`results/CONTRACT.md`](results/CONTRACT.md). Subject-level predictions are never published.
</details>

---

## 🖥️ The app

**Analyse scan**: upload a `.nii` / `.nii.gz` T1-weighted MRI and the app:

1. preprocesses it with N4 → HD-BET → MNI registration (about 1–2 min on a 4 GB GPU),
2. runs the frozen 9-model ensemble: P(CN), P(MCI), P(AD), the predicted stage and the continuum position,
3. shows an interactive 3D viewer (NiiVue) with an **Integrated Gradients / Grad-CAM** overlay,
4. lists the brain regions behind the decision,
5. marks the prediction **confident** or **refer for review** (predictive entropy above the ADNI-validation 80th percentile).

Other pages: **Performance** (model comparison, metrics with CIs, confusion matrices, ROC, training curves), **Explainability** (per-class brain maps and region profiles for ADNI and OASIS-3), **Reliability** (label migration, Shapley shift, continuum score, error detection), **Data** and **About**.

Everything runs on `127.0.0.1`: no uploads, no telemetry, no cloud.

---

## 🚀 Quick start

**You need:**
- Windows 10/11 (Linux/macOS below)
- Python 3.10
- an NVIDIA GPU with CUDA 12.8 drivers (4 GB is enough; CPU works but is slow)
- about 8 GB of disk

```powershell
git clone https://github.com/Rishab-RN/Early-Alzheimers-and-MCI-Detection.git
cd Early-Alzheimers-and-MCI-Detection
powershell -ExecutionPolicy Bypass -File setup.ps1     # venvs + template/atlas + HD-BET weights
.\run_dashboard.bat                                    # opens http://127.0.0.1:8000
```

The trained weights (`models/runs/`, about 500 MB for the final ensemble), the frozen configuration (`models/final_mc.json`) and all aggregate results ship with the repo, so every page and the scan analysis work right after setup. Upload any T1-weighted brain MRI in NIfTI format (for example from [OpenNeuro](https://openneuro.org)); the ADNI example scans are not redistributable, so the example list stays empty unless you add your own (see `app/README.md`).

<details>
<summary><b>No GPU?</b></summary>

Set `ANN_APP_CPU=1` before starting the dashboard to force CPU inference. For a CPU-only install, edit `requirements.txt`: remove the `--extra-index-url` line and the `+cu128` suffixes.
</details>

<details>
<summary><b>Linux / macOS</b></summary>

```bash
python3.10 -m venv .venv-gpu && .venv-gpu/bin/pip install -r requirements.txt
python3.10 -m venv .venv-app && .venv-app/bin/pip install -r app/requirements.txt
.venv-gpu/bin/python src/fetch_references.py && .venv-gpu/bin/python download_hd_bet_weights.py
.venv-app/bin/python -m uvicorn app.server:app --host 127.0.0.1 --port 8000
```
</details>

---

## 🔬 Reproduce the research

The imaging data is **not** redistributable. Apply for free access yourself:

| Cohort | Role | Access |
|---|---|---|
| [ADNI](https://adni.loni.usc.edu/data-samples/access-data/) | train / validation / internal test | IDA account + data use agreement |
| [OASIS-3](https://sites.wustl.edu/oasisbrains/home/oasis-3/) | locked external test | NITRC-IR account + data use terms |

```text
ADNI    : src/adni_select.py → src/fetch_urls.py → src/adni_convert.py
OASIS-3 : python scripts/oasis3/start_background_download.py   (asks for your NITRC login)
Labels  : src/labels_v2.py → src/covariates.py → src/splits.py
Prep    : src/preprocess.py --manifest <csv>   (N4 → HD-BET → MNI affine, QC)
Cache   : src/cache_tensors.py → src/cache_patches.py   (2 mm brain + 1 mm hippocampal patches)
Train   : src/train_mc.py --model resnet3d|medicalnet [--dual] [--head softmax] --seed 0..2
Freeze  : src/baselines_mc.py → src/select_final_mc.py   (ADNI validation only; writes models/final_mc.json)
External: src/evaluate_mc.py --external → src/baselines_mc.py --external → src/compare_mc.py
Analyses: src/shift_mc.py → src/continuum.py → src/fusion.py → src/xai_mc.py → src/sensitivity_mc.py
Assets  : src/make_assets_mc.py
```

`src/run_mc_queue.py` chains all of the above, resumes after interruptions, and guards RAM and power (it stops GPU jobs if the charger is lost). The earlier binary prototypes (`src/train.py`, `src/evaluate.py`, `src/auto_pipeline.py`) are kept for reference.

<details>
<summary><b>🗂️ Repository layout</b></summary>

```text
├── app/                 FastAPI server + React/Vite frontend (prebuilt in app/web/dist)
├── src/                 preprocessing, training, evaluation, XAI, reliability, app engine
├── scripts/oasis3/      OASIS-3 downloader, labels and QC
├── models/              final_mc.json (frozen config) + runs/ (trained checkpoints)
├── results/             aggregate metrics, tables, curves, maps, calibration, figures
├── docs/                PROTOCOL.md (frozen configs), DECISIONS.md, README assets
├── journey.md           research log
├── setup.ps1            one-time setup
└── run_dashboard.bat    start the app
```
</details>

---

## 🗺️ Roadmap

- [x] Leakage-free ADNI + OASIS-3 pipeline with QC and three harmonised label definitions
- [x] One 3-class ordinal model: 3D ResNet, MedicalNet transfer learning, dual-stream; MLP and classical baselines; loss and accuracy curves
- [x] Frozen 9-model ensemble; zero-shot external evaluation with bootstrap CIs; BN-adapt and TENT
- [x] N1 label-shift analysis, N2 continuum score, N3 explanation stability, N4 reliability
- [x] Local app: upload → CN / MCI / AD → explanation → review flag
- [ ] Transformer (Swin) comparison arm
- [ ] AIBL as a second external cohort
- [ ] Journal paper

---

## ⚠️ Disclaimer

**This is research software, not a medical device.** It has not been clinically validated and must not be used for diagnosis or treatment decisions.

## 🙏 Acknowledgements

Data collection and sharing for this project was funded by the Alzheimer's Disease Neuroimaging Initiative (ADNI). Data were provided in part by OASIS-3 (principal investigators T. Benzinger, D. Marcus, J. Morris).

The ROI atlas in `references/` is derived from the Harvard-Oxford cortical and subcortical atlases (Harvard Center for Morphometric Analysis, distributed with [FSL](https://fsl.fmrib.ox.ac.uk)), resampled to MNI152NLin2009cAsym; the template comes from [TemplateFlow](https://www.templateflow.org).

Built with [MONAI](https://monai.io), [HD-BET](https://github.com/MIC-DKFZ/HD-BET), [ANTsPy](https://github.com/ANTsX/ANTsPy), [Captum](https://captum.ai), [nilearn](https://nilearn.github.io), [TemplateFlow](https://www.templateflow.org) and [NiiVue](https://github.com/niivue/niivue).

This is a course project for *Artificial Neural Networks and Deep Learning* (AI2531A), B.Tech CSE (AI & ML), RV College of Engineering.

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:f59e0b,55:4f46e5,100:0b1020&height=110&section=footer" width="100%"/>

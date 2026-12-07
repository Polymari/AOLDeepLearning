# Fairness-Audited & Counterfactual Dermatology AI Workbench

*   **Author:** xdxdxd82
*   **Status:** Proposed
*   **Date:** 2026-12-07

--------------------------------------------------------------------------------

## Overview

The **Fairness-Audited & Counterfactual Dermatology AI Workbench** is a non-clinical research and model-auditing application planned across a 3-week sprint by a solo developer using Google Colab Pro, paired with a 10–15 page academic report and a demonstration video (under 5 minutes) prepared with teammates.

Rather than training a generic skin-lesion classifier for clinical diagnosis, the workbench investigates and exposes two distinct reliability failures in dermatology AI:
1.  **Demographic Skin-Tone Bias (Track A — Clinical Photographs):** Measures whether conditional generative augmentation (`DermDiff`) and deterministic post-hoc per-Fitzpatrick Skin Type (`FST` I–VI) decision thresholds reduce false-negative cancer disparities on underrepresented darker skin tones.
2.  **Spurious Artifact Shortcuts (Track B — Dermoscopic Microscope Images):** Uses masked diffusion counterfactual generation (`FastDiME_Med` as an offline semantic ruler-removal editor) on International Skin Imaging Collaboration (`ISIC 2018`) dermoscopy images—re-scored by Track B `ConvNeXt-Tiny` classifiers—to expose when a model relies on surgical ruler markings rather than lesion morphology, compared against Grad-CAM saliency maps.

--------------------------------------------------------------------------------

## The Problem

Automated skin-lesion classifiers frequently achieve high aggregate test accuracy while exhibiting undetected subgroup degradation on high-risk cohorts and clinical edge cases:

1.  **Severe Skin-Tone Skew and Hidden Data Leakage:** Public clinical datasets are skewed toward lighter skin tones (`FST` I–III). Widely used benchmarks like `Fitzpatrick17k` exhibit broken external image URLs, ~21% near-duplicate images, ~22–32% label noise, and ~4% off-topic samples—causing naive random splits to leak duplicate lesions across training and testing and inflate fairness metrics. Meanwhile, curated open clinical datasets such as `PAD-UFES-20` (2,298 smartphone photographs from 1,373 patients) contain only 11 total `FST` V–VI samples (`FST` V=10, `FST` VI=1) alongside 804 missing-`FST` rows concentrated in non-biopsied benign lesions (dropping missing rows shifts malignant prevalence from ~47.4% to ~72.9%).
2.  **Unexplained Spurious Shortcuts:** In dermoscopic datasets (`ISIC`), clinicians often place physical rulers or ink markers next to lesions suspected of malignancy. Classifiers learn to treat the ruler itself as a cancer signal. Standard Grad-CAM heatmaps only highlight coarse regions of interest and cannot establish empirically *what visual change* (erasing the ruler vs. shrinking the lesion) flips the classifier's decision.
3.  **Solo 3-Week Engineering Constraints:** Running uncached iterative Denoising Diffusion Probabilistic Model (`DDPM`) sampling live in a web UI introduces 10–30 second request latencies and out-of-memory failures on Colab tunnels, while combining two incompatible modalities (clinical smartphone/atlas photographs vs. dermoscopic microscope scans) inside a single shared classifier breaks domain validity.

The proposed workbench addresses these constraints by isolating Track A (clinical skin-tone fairness) and Track B (dermoscopic shortcut counterfactuals) behind explicit modality and split-hygiene boundaries, precomputing diffusion artifacts offline in Colab Pro, and serving a standalone single-process Streamlit auditing interface (`<200ms` cached gallery switches [target]; `<2s` live single-model CPU perturbation [target]).

--------------------------------------------------------------------------------

## Goals

*   **Leak-Free Clinical Fairness Pipeline (Track A):**
    *   Load tabular annotations from `Digital-Dermatology/CleanPatrick` (Hugging Face config `"Combined Annotations"`, full 16,574-row table exposed under HF `split="test"`, README `CC BY-NC-SA 3.0` / HF `cc-by-nc-4.0` tag) and left-join on `md5hash` with cached/mirrored `Fitzpatrick17k` (`data/raw/fitzpatrick17k/fitzpatrick17k.csv` + `images/{md5hash}.jpg`) to recover RGB images, `three_partition_label`, and fine-grained `label`. Filter `fitzpatrick.between(1, 6)` (excluding `-1` sentinels), `off_topic_sample == 0`, and `label_error == 0`, exclude `non-neoplastic` conditions and `actinic keratosis`, preserve singleton rows (`nd_clique < 0` or `NaN`), collapse `nd_clique >= 0` duplicate clusters (`min(md5hash)`), and map `"malignant"` / `"benign"` partitions to Binary Malignancy (`1` vs. `0`).
    *   Group external `PAD-UFES-20` (`CC BY 4.0`) by `patient_id` under Binary Malignancy (`Malignant = {BCC, SCC, MEL}` [Basal Cell Carcinoma, Squamous Cell Carcinoma, Melanoma] vs. `Non-Malignant = {NEV, SEK}` [Nevus, Seborrheic Keratosis]), excluding precancerous Actinic Keratosis (`ACK`, 730 rows) from the primary binary score while reporting an `ACK` positive-call sensitivity sub-analysis (`P(y_hat=1 | diagnostic=="ACK")`).
*   **Subgroup Pooling & Missingness Protocol:**
    *   Evaluate 3-stratum `FST` disparities (`I-II`, `III-IV`, `V-VI`) on the deduplicated `CleanPatrick` held-out test split with both Clopper–Pearson exact and cluster-collapsed image bootstrap (`CleanPatrick`) or `patient_id`-clustered bootstrap (`PAD-UFES-20`) 95% confidence intervals.
    *   Evaluate `PAD-UFES-20` externally using pooled subgroup comparisons (`FST I-II` vs. `FST III-VI`—evaluated per row using `III-IV` / `V-VI` thresholds prior to pooling, while reporting `III-IV` separately and qualitative `n=11` `FST V-VI` case records) and `All Images` vs. `Biopsy-Proven` subsets (`missing` rows apply `global_threshold` in aggregate subsets and remain excluded from labeled `FST` denominators).
*   **Controlled Track A Debiasing & Deterministic Thresholds (With Binary Day-1/Day-5 Fallbacks):** Benchmark `Baseline` vs. `DermDiff-Augmented` (using pinned `diffusers` Stable Diffusion fine-tuning, subject to a Day-1 gated-auth & `>= 24 GB` VRAM check, Day-5 `<= 6.0` GPU-hour and Kernel Inception Distance [`KID <= 0.05`] / full-`train` Fréchet Inception Distance [`FID`] check, and binary fallback to `reweight_only`) with deterministic scalar per-`FST` thresholds fitted exclusively on `CleanPatrick` `val_calib`.
*   **Leak-Free Counterfactual Shortcut Audit (Track B):**
    *   Partition `ISIC 2018 Task 3` (`CC BY-NC`; `Malignant = {MEL [Melanoma], BCC [Basal Cell Carcinoma]}` vs. `Non-Malignant = {NV [Nevus], BKL [Benign Keratosis], DF [Dermatofibroma], VASC [Vascular]}`, excluding precancerous `AKIEC` [Actinic Keratosis]) by `lesion_id` (`ISIC2018_Task3_Training_LesionGroupings.csv`) into disjoint `isic_debias_train` and `isic_audit_test` (`n=250`: `173` ruler-marked + `77` stratified clean controls via `isic_ruler_shortcut_labels.csv`, or dynamic counts under a Day-2 OpenCV border-ruler heuristic fallback).
    *   Gate `nina-weng/FastDiME_Med` (`track_b_cf_mode: "fastdime_med" | "inpaint_fallback"`) strictly on verified `isic_audit_test` split non-overlap and Day-2 Drive/Python 3.9 execution; run `FastDiME_Med` offline strictly on `isic_audit_test` (with native UNet `128/256 <-> 224` resize adapters) and re-score outputs with `track_b_baseline` / `track_b_debiased` for `Counterfactual Flip Rate`, `L1`, and Learned Perceptual Image Patch Similarity (`LPIPS`), falling back to deterministic OpenCV Telea inpainting over ruler masks if gated out.
    *   Train `track_b_debiased` using randomized synthetic distractors (`apply_synthetic_ruler(..., randomized=True)`) and evaluate against held-out default geometry (`Shortcut Reliance Rate`), stratified real-ruler TPR/FPR gaps, and a non-ruler dermoscopic ink-circle/vignette probe.
*   **Hosted Standalone Streamlit Workbench & Day-14 Freeze:** Deliver a single-process Streamlit UI (no `FastAPI` server) backed by four core versioned offline artifact contracts (plus lightweight `val_calib_predictions.parquet` `<50 KB`) frozen by **Day 14** after a Days 9–10 schema smoke test, giving teammates schema-validated tables and visuals for the report and video.
*   **Ethics, Disclaimers & License Compliance:** Enforce persistent non-diagnostic research-auditing banners in the UI and maintain explicit `CC BY-NC-SA 3.0` (`cc-by-nc-4.0` HF tag) / **CreativeML Open RAIL-M** (when SD v1-4 synthesis is enabled) / `CC BY 4.0` / `CC BY-NC` attribution and dataset separation.

--------------------------------------------------------------------------------

## Non-Goals

*   **No Clinical Diagnostic Advice or Custom Patient Uploads:** Does not provide medical triage or diagnostic guidance for real patients, and neither tab accepts arbitrary user photo uploads outside curated held-out audit galleries.
*   **No Training Diffusion Models From Scratch:** Does not pretrain `FastDiME` DDPM or Stable Diffusion backbones from random initialization; Track B reuses existing `FastDiME_Med` diffusion weights (or Telea inpainting fallback), and Track A fine-tunes `CompVis/stable-diffusion-v1-4` via `diffusers` or falls back to `reweight_only` at Day-1/Day-5 gates.
*   **No Cross-Modality Inference:** Does not route clinical photographs (`CleanPatrick`, `PAD-UFES-20`) into the dermoscopic `ISIC` pipeline, nor score `ISIC` images using clinical `FST` thresholds.
*   **No Live Synchronous Diffusion in the UI:** Does not execute iterative DDPM counterfactual generation synchronously inside web UI requests.
*   **No Separate REST Backend or Multi-Model Uncertainty Claims:** Does not deploy a `FastAPI` microservice or Bayesian/ensemble pipelines; displays raw softmax probabilities (2-class CrossEntropy outputs) alongside deterministic subgroup decision thresholds only.
*   **No Unpowered `PAD-UFES-20` `FST V-VI` Headlines:** Does not report `n=11` (`FST` V=10, VI=1) sensitivity gaps as statistical subgroup fairness metrics.

--------------------------------------------------------------------------------

## Open Questions

*   **Question 1 (`CleanPatrick` + `Fitzpatrick17k` Image Yield & `FST` V–VI Counts):** How many `Malignant` vs. `Non-Malignant` decodable images remain in `CleanPatrick` `FST` V–VI after joining `fitzpatrick17k.csv` (`three_partition_label`, `label`) on `md5hash`, preserving singletons (`nd_clique < 0`), collapsing duplicates, and filtering `fitzpatrick.between(1, 6)`? (Day-1 `day1_spike.py` gate: switches to prevalence-preserving stratified `60/20/20` reserving `n_pos >= 30` in `val_calib` if needed; or tries secondary `fitzpatrick_backup_mirror` if `< 50%` decode, cleanly setting `track_a_enabled: false` and pivoting to a Track-B-focused dermoscopic workbench if still below threshold.)
*   **Question 2 (`DermDiff` `diffusers` Auth, `>= 24 GB` VRAM & Fidelity):** Does gated `CompVis/stable-diffusion-v1-4` fine-tuning (`--resolution=512 --gradient_checkpointing`) pass Day-1 HF token auth and L4/A100 (`>= 24 GB` VRAM) 10-step smoke tests, then complete within `<= 6.0` GPU hours with `KID <= 0.05` (or full-`train` `FID <= 50.0`) before the Day-5 `reweight_only` fallback gate?
*   **Question 3 (`FastDiME_Med` Split Overlap, Email-Gated Labels & Python 3.9):** Are `isic_ruler_shortcut_labels.csv` (requested from `ninwe@dtu.dk` on Day 1), `FastDiME_Med` Drive checkpoints, and non-overlapping `isic_audit_test` splits verified functional on Python 3.9 by Day 2—or does Track B activate OpenCV border-ruler heuristics (`heuristic_ruler_labels.csv`) and `"inpaint_fallback"` (`cv2.inpaint`)?

--------------------------------------------------------------------------------

## Critical User Journeys (CUJs)

### CUJ 1: Auditing Clinical Skin-Tone Fairness & Threshold Calibration (Track A)

*   **Given:** A user opens Tab 1 (*Clinical Skin-Tone Fairness — Track A*) of the standalone Streamlit workbench, which displays a persistent non-clinical research disclaimer and loads frozen `CleanPatrick` / `PAD-UFES-20` evaluation manifests and gallery records.
*   **When:** The user selects a held-out clinical sample (filtering by dataset, `FST` group, or `Malignant`/`Non-Malignant` outcome), switches threshold-policy modes (`Baseline`, `Augmented/Reweighted`, and `Global vs. Per-FST Thresholds`), and adjusts exploratory per-`FST` sliders anchored to locked `val_calib` operating points.
*   **Then:** The UI displays precomputed sample softmax probabilities, cached Grad-CAM overlays, and updated `val_calib` subgroup `TPR`/`FPR` metrics within a `<200ms` target (using `val_calib_predictions.parquet` for 100%-`val_calib` exact math while keeping locked `test` scorecards read-only alongside exact sample counts, dual Clopper–Pearson and bootstrap confidence intervals, and `ACK` sensitivity rates).

### CUJ 2: Auditing Dermoscopic Ruler Shortcuts via Precomputed Counterfactuals (Track B)

*   **Given:** A user switches to Tab 2 (*Dermoscopic Shortcut Audit — Track B*), which isolates `ISIC 2018` (`224x224`) gallery images and loads offline-precomputed counterfactual artifacts (`FastDiME_Med` or OpenCV Telea fallback) alongside CPU-loaded `Baseline ISIC` and `Counterfactual-Debiased ISIC` weights.
*   **When:** The user selects an `ISIC` audit case (from `isic_audit_test`) or applies an interactive discrete synthetic OpenCV ruler perturbation (`position`, `scale`, and active `model_id` selector) on a clean `ISIC` lesion.
*   **Then:** For static gallery selections, the UI renders cached probabilities, Grad-CAM, and precomputed counterfactual + difference maps within a `<200ms` target; when the interactive synthetic ruler toggle runs single-model CPU perturbation, it recomputes probabilities and Grad-CAM for the active model on CPU within a `<2s` target alongside aggregate `Counterfactual Flip Rate`, `L1`/`LPIPS` proximity, stratified real-ruler TPR/FPR gaps, and `Shortcut Reliance Rate` cards.

### CUJ 3: Reproducible Offline Colab Batch Execution & Teammate Handoff

*   **Given:** The developer runs isolated offline Colab Pro batch pipelines for Track A (`CleanPatrick` + `Fitzpatrick17k` `md5hash` join, `DermDiff` vs. `reweight_only`, 2-class training, deterministic calibration, `PAD-UFES-20` evaluation) and Track B (Python 3.9 `FastDiME_Med` counterfactual generation + PyTorch 2.x `ISIC` classifier training and randomized distractor debiasing).
*   **When:** All Day-14 experimental runs complete, pass split-disjointness (`splits.json`), and merge via `merge_artifacts.py` (following an early Days 9–10 Streamlit schema smoke test against `--mode track_a_only` outputs).
*   **Then:** The batch pipeline exports versioned manifests, `val_calib_predictions.parquet`, precomputed counterfactual/Grad-CAM/source PNGs, fairness CSV/JSON tables, and report figures into `artifacts/`, unblocking teammates to finalize the 10–15 page report and record the demo video while the Streamlit UI loads those artifacts without schema errors.

--------------------------------------------------------------------------------

## Technical Plan (Architecture)

The system uses an **Offline Batch Compute / Online CPU Serve** split. Compute-intensive generative training, counterfactual DDPM sampling, and dataset-wide metric sweeps run in Google Colab Pro batch workers and export versioned static files into `artifacts/`. The user-facing application is a **single-process Streamlit web app** (no `FastAPI` service and no runtime diffusion dependencies) serving precomputed counterfactual visuals and running interactive discrete single-model CPU classification, Grad-CAM perturbation, and threshold recalculation.

### 1. System Architecture & Data Flow

```mermaid
flowchart TD
    subgraph Prep["Shared Ingestion & Split Preparation (PyTorch 2.x)"]
        CP["CleanPatrick (Combined Annotations) + Fitzpatrick17k md5hash Join"] --> SPL["splits.json + splits_records.parquet + isic_cf_input.csv"]
        PAD["PAD-UFES-20 (CC BY 4.0) Patient-Grouped OOD & ACK Manifest"] --> SPL
        ISIC["ISIC 2018 Task 3 (LesionGroupings + Ruler Labels or Heuristic)"] --> SPL
    end

    subgraph OfflineA["Offline Worker A (Colab Pro — PyTorch 2.x / timm / diffusers)"]
        SPL -->|"Day-1 L4/A100 Micro-Check -> Day-5 Gate"| DD["SD v1-4 diffusers Synthesis + KID/FID Screen vs. reweight_only"]
        DD --> CLFA["Track A ConvNeXt-Tiny (2-Class CrossEntropy)"]
        CLFA --> CAL["Joint Grid Search Calibration (val_calib) + Evaluation"]
    end

    subgraph OfflineB_CF["Offline Worker B-CF (Isolated Python 3.9 — Stdlib CSV/JSON Only)"]
        SPL -->|"isic_cf_input.csv (isic_audit_test)"| FD["FastDiME_Med (or OpenCV inpaint_fallback)"]
    end

    subgraph OfflineB_Train["Offline Worker B-Train (Colab Pro — PyTorch 2.x / timm)"]
        SPL -->|"isic_debias_train"| TRB["Train track_b_baseline (ConvNeXt-Tiny)"]
        TRB -->|"Randomized Synthetic Distractors"| DEB["Fine-Tune track_b_debiased & Re-Score CFs"]
    end

    FD -.->|"Precomputed CF PNGs"| DEB
    CAL --> MRG["merge_artifacts.py -> Validated artifacts/ Bundle"]
    FD --> MRG
    DEB --> MRG

    subgraph OnlineUI["Standalone Single-Process Streamlit App (HF Spaces CPU 16 GB RAM)"]
        MRG --> T1["Tab 1: Clinical Skin-Tone Fairness — Track A (Gallery-Locked + Full val_calib Sliders)"]
        MRG --> T2["Tab 2: Dermoscopic Shortcut Audit — Track B (Cached CFs + Interactive Discrete Ruler Test)"]
    end
```

### 2. Offline Batch Pipelines & Environment Isolation

Pipeline parameters, seeds, thresholds, and dataset directory paths are governed centrally by `configs/pipeline.yaml` (shared Track A/B ingestion lives in `src/common/datasets.py`):

1.  **Track A Pipeline (`offline_ml/track_a/`, PyTorch 2.x):**
    *   **Data Hygiene & Split Manifest (`splits.json`, `splits_records.parquet`):** Loads `Digital-Dermatology/CleanPatrick` (HF config `"Combined Annotations"`, full table exposed under HF `split="test"`), left-joins `md5hash` against cached/mirrored `Fitzpatrick17k` (`fitzpatrick17k.csv` + `images/{md5hash}.jpg`) to recover `three_partition_label` and `label`, filters `fitzpatrick.between(1, 6)` (removing `-1`), `off_topic_sample == 0`, `label_error == 0`, excludes `"non-neoplastic"` and `label == "actinic keratosis"`, preserves singleton rows (`nd_clique < 0` or `NaN`), collapses `nd_clique >= 0` clusters (`min(md5hash)`), and maps `"malignant" -> 1` / `"benign" -> 0`. Runs stratified `70/15/15` splitting (`train` / `val_calib` / `test`), reallocating via prevalence-preserving stratified `60/20/20` (`n_pos >= 30` floor in `val_calib`) if needed. `PAD-UFES-20` is grouped by `patient_id` (`fitspatrick` column). If `< 50%` of `Fitzpatrick17k` images decode across primary and `fitzpatrick_backup_mirror`, sets `track_a_enabled: false` cleanly.
    *   **Day-1 / Day-5 Generative Gate (`DermDiff`):** Verifies HF token access to `CompVis/stable-diffusion-v1-4` and runs a 10-step `diffusers` `train_text_to_image.py` VRAM check on Colab Pro (`>= 24 GB` L4/A100 GPU, `--gradient_checkpointing`) on Day 1 (`reweight_only` if unavailable). If enabled, fine-tunes on `CleanPatrick` `train`, generates synthetic `FST` V–VI samples (`safety_checker=None`, `512->224` resize), writes `dermdiff_manifest.parquet` + `dermdiff_report.json` (`effective_augment_mode`), and gates Day-5 promotion on runtime `<= 6.0h` and `KID <= 0.05` (or `FID <= 50.0` at `N=2000` vs. full `train`).
    *   **Classifier & Deterministic Threshold Policies:** Trains 2-class `ConvNeXt-Tiny` (`nn.CrossEntropyLoss`) under `track_a_baseline` and `track_a_augmented`, carving a stratified 10% early-stopping holdout (`val_auroc`) from `train`. Fits pooled Youden's J $\tau_{\text{global}}$ and joint 3-stratum thresholds $\tau_g$ (`I-II`, `III-IV`, `V-VI`) on `CleanPatrick` `val_calib` over `0.05` discrete steps (`[0.05..0.95]`) minimizing `Equalized Odds Gap = max(EOD, ΔFPR)` with `TPR` / specificity floors (`>= 0.70`, relaxing jointly to `0.50` then unconstrained argmin).
2.  **Track B Pipeline (`offline_ml/track_b/`, Hybrid Python 3.9 CF + PyTorch 2.x Classifiers):**
    *   **Environment Decoupling:** Confines Python 3.9 (`environments/track_b_py39.yml`: `nina-weng/FastDiME_Med`, `openai/guided-diffusion`, `conda-forge` `mpi4py`/`openmpi`, pinned `pytorch`/`torchvision`/`numpy<2`/`pillow`/`scipy`/`tqdm`) strictly to `day1_fastdime_check.py` and `precompute_counterfactuals.py`, decoupled from `src/`/`pydantic` by reading plain `./artifacts/isic_cf_input.csv` via stdlib `csv`. Executes classifier training, debiasing, and evaluation in PyTorch 2.x.
    *   **Disjoint `ISIC 2018` Split & `track_b_baseline`:** Maps `ISIC 2018 Task 3` (`{MEL, BCC} -> 1`, `{NV, BKL, DF, VASC} -> 0`, `AKIEC` excluded), groups by `ISIC2018_Task3_Training_LesionGroupings.csv` `lesion_id`, and forms `isic_audit_test` (`n=250`: `173` ruler + `77` clean via `isic_ruler_shortcut_labels.csv`, or dynamic `min(n_detected, 175)` ruler + remainder stratified clean controls under OpenCV Day-2 heuristic `heuristic_ruler_labels.csv`). Verifies shortcut prevalence in `isic_debias_train` and trains 2-class `track_b_baseline` (`ConvNeXt-Tiny`).
    *   **Counterfactual Precomputation & Debiasing:** Gates `FastDiME_Med` (`track_b_cf_mode: "fastdime_med" | "inpaint_fallback"`) on verified `isic_audit_test` non-overlap and Day-2 Drive/Python 3.9 pass; otherwise runs deterministic OpenCV Telea inpainting (`cv2.inpaint`) over detected ruler masks. Runs CF generation strictly on `isic_audit_test` ruler-marked images (with `128/256 <-> 224` UNet resize adapters; copying clean controls cleanly as identity baselines), then re-scores counterfactuals with `track_b_baseline` and `track_b_debiased` (`Counterfactual Flip Rate`, `L1`, `LPIPS`). Fine-tunes `track_b_baseline` into `track_b_debiased` using randomized synthetic OpenCV distractors (`apply_synthetic_ruler(..., randomized=True)`), evaluating against held-out default geometry, stratified real-ruler TPR/FPR gaps, and a non-ruler dermoscopic ink-circle/vignette probe.

### 3. Artifact Handoff Contracts (`artifacts/`)

Offline Colab jobs (`offline_ml/merge_artifacts.py`) and the standalone Streamlit app communicate through **four** core versioned schema files plus lightweight `val_calib_predictions.parquet` (`<50 KB`, zero PNGs) and showcase-capped `224x224` PNG caches (`artifacts/cache/{images,gradcam,fastdime}/`, `<= 250` visual samples/track):
1.  **`splits.json` (`SplitManifest`) & `splits_records.parquet` (`SplitRecord`):** Track A (`CleanPatrick`, `PAD-UFES-20`) and Track B (`ISIC 2018`) filter telemetry, `track_a_enabled` flag, zero-overlap assertions, and sample-level split records.
2.  **`models_manifest.json` (`ModelBundleManifest`):** Trained checkpoints (`track_a_baseline`, `track_a_augmented`, `track_b_baseline`, `track_b_debiased`), `modality`, `backbone`, `image_size`, `requires_live_cpu_inference: bool`, `checkpoint_relpath`, SHA-256 verification digest, and `hf_repo_id`.
3.  **`audit_gallery.parquet` (`AuditSampleRecord`):** Showcase-capped (`<= 250`/track) gallery records across `CleanPatrick` (`val_calib`, `test`), `PAD-UFES-20` (`external_ood`), and `ISIC 2018` (`test`), using uniform flat prediction/Grad-CAM columns (`baseline_prob`, `variant_prob`, `baseline_gradcam_relpath`, `variant_gradcam_relpath`) plus optional `fastdime_*` PNG paths (`cache/...` relative to `AUDIT_ARTIFACTS_DIR`).
4.  **`val_calib_predictions.parquet` (`ValCalibRecord`) & `scorecards.json` (`EvaluationScorecard`):** `val_calib_predictions.parquet` stores 100% of `CleanPatrick` `val_calib` scalar probabilities for exact live Tab 1 slider recalculation. `scorecards.json` embeds calibrated `threshold_profiles: dict[str, ThresholdProfile]` (`I-II`, `III-IV`, `V-VI`, `global`), composite `track_a_metrics` (`"{model_id}:{policy}:{dataset_subset}"`: dual Clopper–Pearson + bootstrap CIs, `EOD`, `ΔFPR`, `Equalized Odds Gap`), `ack_sensitivity`, `pad_qualitative_fst_v_vi` summaries, and `track_b_metrics: Optional[dict[str, TrackBScorecard]]`.

### 4. Standalone Streamlit UI & Metric Definitions

*   **Gallery-Locked Two-Tab Modality Isolation:**
    *   **Tab 1 (`Clinical Skin-Tone Fairness — Track A`):** Locked to curated `CleanPatrick` and `PAD-UFES-20` galleries (renders unavailability banner if `track_a_enabled == false`). Displays precomputed softmax probabilities and cached Grad-CAM overlays across `Baseline`, `Augmented/Reweighted`, and `Global vs. Per-FST Thresholds` modes within a `<200ms` target; interactive per-`FST` sliders recompute 100%-`val_calib` `TPR`/`FPR`/`EOD`/`ΔFPR` live from `val_calib_predictions.parquet` while keeping `test` scorecards locked and showing `All Images` vs. `Biopsy-Proven` (`missing` rows apply `global_threshold` and stay outside subgroup `I-II`/`III-VI` denominators) and `ACK` sensitivity.
    *   **Tab 2 (`Dermoscopic Shortcut Audit — Track B`):** Renders an explicit pending-artifacts banner when `track_b_metrics is None`; otherwise serves `isic_audit_test` (`224x224`) gallery images with cached `Baseline ISIC` vs. `Counterfactual-Debiased ISIC` scores, Grad-CAMs, and precomputed counterfactual + difference maps within a `<200ms` target. On clean `ISIC` lesions, discrete synthetic OpenCV ruler controls (`position` in 4 corners, `scale` in `[0.20, 0.35, 0.50, 0.65]`, active `model_id`) run single-model CPU inference + `pytorch-grad-cam` behind `@st.cache_data` within a `<2s` target.
*   **Formal Metric Definitions:**
    *   **Equal Opportunity Difference (`EOD`):** $\max_g \text{TPR}_g - \min_g \text{TPR}_g$ (malignant sensitivity gap across `FST` strata).
    *   **False-Positive Rate Disparity ($\Delta\text{FPR}$):** $\max_g \text{FPR}_g - \min_g \text{FPR}_g$ (false-positive gap across `FST` strata).
    *   **Equalized Odds Gap:** $\max(\text{EOD}, \Delta\text{FPR})$ (worst-case equalized-odds disparity across sensitivity and false alarms).
    *   **Counterfactual Flip Rate:** Percentage of ruler-marked `ISIC` audit samples whose `track_b_baseline` / `track_b_debiased` predicted label flips under counterfactual edits (alongside `L1` and `LPIPS` averaged strictly over `has_ruler_shortcut == True`).
    *   **Shortcut Reliance Rate:** Paired metric on clean `ISIC` audit images comparing unmodified vs. held-out default synthetic-ruler-perturbed predictions (`position="bottom_right"`, `scale=0.45`: $\Delta\text{Acc}_{\text{pair}} = \text{Acc}_{\text{clean}} - \text{Acc}_{\text{ruler}}$ and $\Delta\text{FPR}_{\text{ruler}} = \text{FPR}_{\text{ruler}} - \text{FPR}_{\text{clean}}$), reported alongside `y_true`-stratified real-ruler TPR/FPR gaps (`real_ruler_tpr_gap`, `real_ruler_fpr_gap`) and non-ruler dermoscopic ink-circle probe `ood_distractor_acc_drop`.

### 5. 21-Day Solo Execution Schedule & Gates

*   **Days 1–2 (Spike & Asset Gate):** Verify `CleanPatrick` `"Combined Annotations"` + `Fitzpatrick17k` `md5hash` decode rate (or `track_a_enabled: false` fallback), `PAD-UFES-20` counts, `ISIC 2018` downloads, `ninwe@dtu.dk` request + Day-2 heuristic fallback for `isic_ruler_shortcut_labels.csv`, Track B CF mode (`fastdime_med` vs. `inpaint_fallback`) + split check, and 10-step `diffusers` `>= 24 GB` VRAM micro-benchmark.
*   **Days 3–5 (Track A Baseline & Day-5 Binary Gate):** Lock `splits.json` / `splits_records.parquet`, train `track_a_baseline`, run SD v1-4 synthesis (if Day-1 passed); trigger binary `reweight_only` fallback if runtime `> 6.0h` or `KID > 0.05` / `FID > 50.0`.
*   **Days 6–8 (Track A Calibration & OOD):** Train augmented/reweighted classifier, fit deterministic `val_calib` joint thresholds, evaluate `CleanPatrick` + `PAD-UFES-20`, export Track A PNGs/scorecards/`val_calib_predictions.parquet`, and run `merge_artifacts.py --mode track_a_only`.
*   **Days 9–10 (Early UI Schema Smoke Test + Track B Start):** Validate Phase 3 Streamlit app + `pytest tests/test_app_smoke.py` directly against `./artifacts/` (`track_a_only` mode); start Track B `track_b_baseline` training (PyTorch 2.x) and offline counterfactual precomputation (`n=250`).
*   **Days 11–14 (Track B Debiasing & Day-14 Freeze):** Train `track_b_debiased` (randomized synthetic distractors), run full `merge_artifacts.py --mode full` to freeze contracts + report CSVs/plots on **Day 14**, and hand off to teammates for the 10–15 page report.
*   **Days 15–21 (Container Polish, Hosting & Report/Video Sync):** Upload Track B live-inference weights to Hugging Face Model Hub, build and verify Hugging Face Spaces CPU container, audit teammate report tables against `scorecards.json`, and capture demo video.

--------------------------------------------------------------------------------

## Alternatives Considered

### Alternative A: Using `PAD-UFES-20` as the Primary `FST` V–VI Fairness Benchmark

*   **Pros:** `PAD-UFES-20` carries `CC BY 4.0` licensing, biopsy-proven malignant labels, and smartphone photographs matching clinical deployment.
*   **Cons:** Contains only 10 `FST` V images and 1 `FST` VI image (`n=11` total) alongside 804 `Missing`-`FST` rows concentrated in non-biopsied benign lesions (omitting missing rows shifts malignancy prevalence from ~47.4% to ~72.9%). Fitting subgroup thresholds or reporting `FST` V–VI recall rates on `n=11` yields high single-sample variance.
*   **Decision:** Use deduplicated `CleanPatrick` splits as the primary `FST` I–VI fairness and threshold-calibration benchmark, positioning `PAD-UFES-20` as an external clinical generalization test (`FST` I–II vs. `III–VI` + `All Images` vs. `Biopsy-Proven` missingness audit + qualitative `n=11` case analysis).

### Alternative B: Unified Single-Upload Pipeline Routing One Image Across Both Tracks

*   **Pros:** Exposes a single unified upload workflow across both fairness and shortcut checks.
*   **Cons:** `CleanPatrick` and `PAD-UFES-20` contain clinical macro/smartphone photographs, whereas `FastDiME_Med` pretrained checkpoints were trained on `ISIC` dermoscopic images. Routing clinical photographs into a dermoscopic DDPM—or applying clinical `FST` thresholds to dermoscopic images lacking `FST` metadata—produces out-of-distribution hallucinations and unfaithful explanations. Allowing arbitrary uploads in Tab 1 also introduces unvalidated out-of-distribution inputs that binary softmax entropy cannot detect reliably.
*   **Decision:** Enforce two gallery-locked, modality-isolated tabs (`Tab 1: Clinical Skin-Tone Fairness — Track A` vs. `Tab 2: Dermoscopic Shortcut Audit — Track B`).

### Alternative C: Live `FastAPI` Backend + Colab Tunnel Running On-Demand `FastDiME` DDPM

*   **Pros:** Supports live counterfactual generation on arbitrary user-uploaded images rather than a fixed held-out gallery.
*   **Cons:** `FastDiME_Med` runs ~160 guided DDPM denoising steps per image (10–30 seconds on GPU), causing HTTP timeouts, CUDA out-of-memory failures on 16 GB T4 GPUs, and grading-time downtime when Colab Pro sessions sleep or tunnels reset. Maintaining a separate `FastAPI` backend also adds CORS, base64 serialization, and two-process deployment overhead for one developer.
*   **Decision:** Replace with offline batch counterfactual precomputation (`n=250` stratified `ISIC` audit images) and a standalone single-process Streamlit app.

### Alternative D: Minimalist Single-Track Scope or Speculative Three-Way Fallback (`sd15_lora`)

*   **Pros:** Cutting `DermDiff` or Track B reduces engineering scope; alternatively, keeping an `sd15_lora` middle fallback adds a backup generative model if SD v1-4 fine-tuning fails.
*   **Cons:** Cutting Track B removes counterfactual shortcut auditing from the report, whereas building a second bespoke `sd15_lora` diffusion pipeline after Day 5 creates speculative engineering overhead within a 14-day coding window.
*   **Decision:** Retain both Track A and Track B governed by binary Day-1/Day-5 gates (`dermdiff` vs. `reweight_only`; `fastdime_med` vs. `inpaint_fallback`), eliminating bespoke `sd15_lora` code paths.

### Alternative E: Collapsing Precancerous `ACK` into `Malignant` or `Non-Malignant` in Primary Metrics

*   **Pros:** Retains all 2,298 `PAD-UFES-20` images inside one binary evaluation metric without exclusion filtering.
*   **Cons:** Actinic Keratosis (`ACK`, 730 rows = 31.8% of `PAD-UFES-20`) is precancerous dysplasia rather than benign nevi or invasive carcinoma; forcing it into either binary class distorts malignant sensitivity comparisons against `CleanPatrick`.
*   **Decision:** Exclude `ACK` from primary binary metrics (`{BCC, SCC, MEL}` vs. `{NEV, SEK}`) while reporting a dedicated `ACK` positive-call sensitivity sub-analysis.

--------------------------------------------------------------------------------

## Risks & Mitigations

| Risk Category | Failure Mode | Likelihood / Impact | Mitigation |
| --- | --- | --- | --- |
| **External Dependency (Track A)** | `Fitzpatrick17k` image mirror returns `< 50%` decodable `md5hash` files on Day 1 | Medium / High | Try secondary `fitzpatrick_backup_mirror` configured in `pipeline.yaml`; if still below threshold or `FST V-VI` `n_pos < 15`, disable Track A (`track_a_enabled: false`) cleanly and pivot to Track-B-focused dermoscopic evaluation. |
| **External Dependency (Track B)** | Email-gated `isic_ruler_shortcut_labels.csv` (`ninwe@dtu.dk`) unreceived, Drive archive fails, Python 3.9 build fails, or split overlaps | Medium / High | Run OpenCV border-ruler heuristic (`heuristic_ruler_labels.csv`) if annotations are unavailable by Day 2; separate label vs. CF gates (`track_b_cf_mode: "inpaint_fallback"` using `cv2.inpaint` Telea if Drive/Python 3.9/disjointness checks fail). |
| **Data Power** | Post-filter `CleanPatrick` `FST` V–VI malignant count is `<30` for 15% `val_calib` | Medium / High | Measure exact post-filter counts in `day1_spike.py`; automatically reallocate to prevalence-preserving stratified `60/20/20` reserving an `n_pos >= 30` floor in single-checkpoint `val_calib`. |
| **Generative Leakage & Compute** | `CompVis/stable-diffusion-v1-4` (`>= 24 GB` VRAM, gated HF license) exceeds Colab tier, `> 6.0h`, or `KID > 0.05` / `FID > 50.0` | Medium / Medium | Run 10-step HF auth + L4/A100 VRAM micro-benchmark on Day 1 (`day1_spike.py`) and gate Day-5 promotion behind `<= 6.0h` + `KID <= 0.05` / full-`train` `FID <= 50.0`, flipping to `reweight_only` on failure. |
| **Deployment & Memory** | Hugging Face Spaces (CPU Basic 16 GB RAM) exceeds budget or saturates 2 vCPUs | Low / High | Install CPU-only PyTorch wheels, prefetch/load only `track_b_*` pure-tensor weights, cap RSS `<= 4 GB`, precompute showcase PNGs, discretize Tab 2 ruler sliders behind `@st.cache_data`, and set `torch.set_num_threads(2)`. |
| **Security & Supply Chain** | Unsafe checkpoint deserialization, unverified downloads, raw image leaks, or CPU exhaustion | Low / High | Enforce `.safetensors` or pure `state_dict()` `torch.load(..., weights_only=True)`, verify SHA-256 digests on HF Hub checkpoints, keep `data/raw/`, `external/`, and `.pt` files excluded via `.gitignore`, and discretize CPU perturbation controls. |
| **Schedule Risk** | Late Streamlit schema mismatch discovered after Day-14 report freeze | Medium / High | Scaffold `app/` and `tests/test_app_smoke.py` cleanly in Phase 3 and run `merge_artifacts.py --mode track_a_only` + smoke tests against `./artifacts/` on Days 9–10 before Day-14 freeze. |

--------------------------------------------------------------------------------

## Non-Functional Requirements

*   **Ethics, Clinical Safety & Licensing:**
    *   Display a persistent non-clinical research disclaimer banner at the top of every Streamlit tab prohibiting diagnostic or patient triage use.
    *   Enforce license segregation: `CleanPatrick` (`CC BY-NC-SA 3.0` README / HF `cc-by-nc-4.0` tag), Track A derivative weights (**CC BY-NC-SA 3.0**, plus **CreativeML Open RAIL-M** when SD v1-4 synthesis is used), `PAD-UFES-20` (**CC BY 4.0**), and `ISIC 2018` (**CC BY-NC**). Keep raw datasets, third-party clones, and large model weights excluded from version control via `.gitignore` and Hub download scripts, and document licenses in `MODEL_CARD.md` and `NOTICE`.
*   **Performance & Latency:**
    *   Cached counterfactual/Grad-CAM gallery switches and `val_calib` threshold slider updates in Streamlit stay within a `<200ms` target (reading `val_calib_predictions.parquet` directly; CIs remain precomputed).
    *   Live single-model CPU classifier, `pytorch-grad-cam`, and discrete interactive synthetic ruler perturbation on Hugging Face Spaces (CPU Basic, 16 GB RAM) operate within a `<2s` target per image with peak container RSS `<= 4 GB`.
*   **Reproducibility & Rollback:**
    *   Freeze `splits.json`, `splits_records.parquet`, `models_manifest.json`, `audit_gallery.parquet`, `val_calib_predictions.parquet`, and `scorecards.json` by Day 14 with automated zero-overlap assertions.
    *   Isolate Track A generative mode (`augment_mode: "dermdiff" | "reweight_only"`) and Track B CF mode (`track_b_cf_mode: "fastdime_med" | "inpaint_fallback"`) in `configs/pipeline.yaml` so downstream evaluation and UI rendering proceed independently on fallback.

--------------------------------------------------------------------------------

## Additional Resources

*   Munia, N., & Imran, A.-A.-Z. (2025). *DermDiff: Generative Diffusion Model for Mitigating Racial Biases in Dermatology Diagnosis* ([arXiv:2503.17536](https://arxiv.org/abs/2503.17536), [GitHub: Munia03/DermDiff](https://github.com/Munia03/DermDiff)).
*   Weng, N., Pegios, P., Petersen, E., Feragen, A., & Bigdeli, S. (2024). *Fast Diffusion-Based Counterfactuals for Shortcut Removal and Generation* (ECCV 2024 Oral, [arXiv:2312.14223](https://arxiv.org/abs/2312.14223), [GitHub: nina-weng/FastDiME_Med](https://github.com/nina-weng/FastDiME_Med)).
*   `Digital-Dermatology/CleanPatrick` ([Hugging Face](https://huggingface.co/datasets/Digital-Dermatology/CleanPatrick), `CC BY-NC-SA 3.0` / `cc-by-nc-4.0` deduplicated/cleaned `Fitzpatrick17k` benchmark).
*   Pacheco, A. G. C., et al. (2020). *PAD-UFES-20: A skin lesion dataset composed of patient data and clinical images collected from smartphones* ([Mendeley DOI 10.17632/zr7vgbcyr2.1](https://doi.org/10.17632/zr7vgbcyr2.1), `CC BY 4.0`).
*   Codella, N., et al. (2019). *Skin Lesion Analysis Toward Melanoma Detection 2018: A Challenge Hosted by the International Skin Imaging Collaboration (ISIC)* ([ISIC Archive](https://challenge.isic-archive.com/data/), `CC BY-NC`).

--------------------------------------------------------------------------------

## Future Improvements

*   **External `DDI` Validation:** Evaluate Track A models on Stanford AIMI's biopsy-confirmed Diverse Dermatology Images (`DDI`) once clinical data access terms are cleared after the 3-week course window.
*   **External Continuous Skin-Tone Proxy (`ITA`):** Add an offline Chardon-6 perilesional Individual Typology Angle (`ITA`) estimator as a research addendum to audit missing-`FST` rows (`PAD-UFES-20`, `n=804`) once calibrated lighting controls are available.
*   **Native Clinical-Domain Counterfactuals:** Train a unified conditional latent diffusion model directly on clinical photographs (`CleanPatrick` + `PAD-UFES-20`) so `FastDiME`-style counterfactuals and skin-tone edits operate on the same clinical image modality.
*   **Conformal Prediction Sets:** Add split-conformal coverage guarantees per `FST` subgroup beyond raw softmax thresholding.

--------------------------------------------------------------------------------

## Detailed Implementation Plan

Implementation is partitioned into **five incremental phases**. Each phase leaves the repository in a buildable, testable state with an explicit verification gate.

### Phase 1: Governance, Environment Isolation, Schemas & Shared Utilities

*   **Phase Gate:** `ruff check src tests` and `pytest tests/test_contracts.py tests/test_splits_and_metrics.py -v` pass.

#### 1. `./.gitignore`, `./README.md`, `./NOTICE`, and `./MODEL_CARD.md` (Create)
*   **Type / Scope:** Repository Configuration & Governance
*   **Proposed Changes:**
    *   `./.gitignore`: Prevent untracked `data/raw/`, `external/`, `pretrained_models/`, `*.pt`, `*.safetensors`, and temporary caches from being staged or committed (while allowing bounded curated `./artifacts/` schema JSON/Parquet/PNG showcase assets).
    *   `./README.md`: Document Colab Pro Day-1/Day-5 CLI gate commands (`--config configs/pipeline.yaml --artifacts-dir ./artifacts`), isolated Python 3.9 `FastDiME_Med` (`external/FastDiME_Med`, or `"inpaint_fallback"`) vs. PyTorch 2.x batch execution order, Hugging Face Spaces launch (`streamlit run app/streamlit_app.py`), and non-clinical research scope.
    *   `./NOTICE`: Separate dataset and derivative license attributions (`CleanPatrick` & Track A weights under `CC BY-NC-SA 3.0`, noting HF `cc-by-nc-4.0` tag; `CompVis/stable-diffusion-v1-4` weights under `CreativeML Open RAIL-M` when used; `PAD-UFES-20` under `CC BY 4.0`; `ISIC 2018` under `CC BY-NC`; `FastDiME_Med` and `DermDiff` citations).
    *   `./MODEL_CARD.md`: Document intended auditing use, prohibited diagnostic use, `CreativeML Open RAIL-M` restrictions when generative augmentation is active, `PAD-UFES-20` `FST` V–VI (`n=11`) limitations, and 804 missing-`FST` biopsy confounding.

#### 2. `./pyproject.toml`, `./requirements-app.txt`, `./environments/track_a_colab.txt`, and `./environments/track_b_py39.yml` (Create)
*   **Type / Scope:** Dependency & Environment Isolation
*   **Proposed Changes:**
    *   `./pyproject.toml`: Configure `[project.optional-dependencies]` (`dev = ["pytest>=8.0.0", "ruff>=0.4.0"]`), `[tool.pytest.ini_options]` (`pythonpath = ["."]`), and `[tool.ruff]` (`target-version = "py310"`, `line-length = 100`), plus project metadata.
    *   `./requirements-app.txt`: Specify minimum-bounded runtime dependencies (`streamlit>=1.43.0`, `torch>=2.2.0`, `torchvision>=0.17.0`, `timm>=1.0.0`, `grad-cam>=1.5.0`, `opencv-python-headless>=4.9.0`, `scikit-learn>=1.4.0`, `scipy>=1.12.0`, `pydantic>=2.6.0`, `pandas>=2.2.0`, `pyarrow>=15.0.0`, `matplotlib>=3.8.0`, `safetensors>=0.4.0`, `huggingface-hub>=0.23.0`), excluding `pytest`, `ruff`, `diffusers`, `guided-diffusion`, `mpi4py`, `fairlearn`, `pyyaml`, and `fastapi`.
    *   `./environments/track_a_colab.txt`: PyTorch 2.x Colab Pro batch dependencies covering both Track A and Track B classifier training/evaluation (`pyyaml`, `datasets`, `accelerate>=0.28.0`, `transformers>=4.38.0`, `diffusers==0.27.2`, `torchmetrics[image]`, `torch-fidelity`, `lpips>=0.1.4`, `timm>=1.0.0`, `grad-cam>=1.5.0`, `opencv-python-headless`, `pydantic>=2.6.0`, `pandas`, `pyarrow`, `scikit-learn`, `scipy`, `safetensors>=0.4.0`), invoking `diffusers` `train_text_to_image.py` directly without cloning `Munia03/DermDiff`.
    *   `./environments/track_b_py39.yml`: Isolated Conda spec (`python=3.9`, `pytorch=1.13.1`, `torchvision=0.14.1`, `pytorch-cuda=11.7`, `numpy<2`, `pillow`, `scipy`, `tqdm`, `openmpi`, `conda-forge::mpi4py`, `pandas`, `lpips`, `gdown`, `blobfile`, `pyyaml`, `pip: ["git+https://github.com/openai/guided-diffusion.git"]` + cloned `external/FastDiME_Med` on `PYTHONPATH`) used **only** by `day1_fastdime_check.py` and `precompute_counterfactuals.py` without importing `src/` or `pydantic`.

#### 3. `./configs/pipeline.yaml` and `./src/common/config.py` (Create)
*   **Type / Scope:** Pipeline Configuration & Loader (parsed exclusively by `offline_ml/`)
*   **Proposed Changes:** Specify pipeline configuration settings: `seed: 42`, `image_size: 224`, `backbone: "convnext_tiny"`, `num_classes: 2`, `raw_fitzpatrick_dir: "data/raw/fitzpatrick17k"`, `fitzpatrick_backup_mirror: "https://github.com/mattgroh/fitzpatrick17k"`, `raw_pad_dir: "data/raw/pad_ufes_20"`, `raw_isic_dir: "data/raw/isic_2018"`, `hf_repo_id: "xdxdxd82/derm-fairness-auditor-weights"`, `augment_mode: "dermdiff"` (`"dermdiff" | "reweight_only"`), `track_b_cf_mode: "fastdime_med"` (`"fastdime_med" | "inpaint_fallback"`), `dermdiff_max_gpu_hours: 6.0`, `dermdiff_max_train_steps: 3000`, `dermdiff_max_synthetic_samples: 2000`, `dermdiff_max_kid: 0.05`, `dermdiff_max_fid: 50.0`, `train_epochs: 15`, `train_batch_size: 32`, `train_lr: 1.0e-4`, `train_weight_decay: 1.0e-2`, `reweight_max_cap: 5.0`, `gallery_showcase_cap: 250`, `fastdime_tau: 160`, `fastdime_tau_w: 80`, `fastdime_model_var: "FastDiME-2+"`, and `track_b_audit_count: 250`; expose `load_pipeline_config(path) -> dict` in `src/common/config.py`.

#### 4. Package Initializers (`src/`, `offline_ml/`, `app/`, `tests/`) (Create)
*   **Type / Scope:** Python Package Structure
*   **Proposed Changes:** Add empty `__init__.py` initializers across `src/`, `src/contracts/`, `src/common/`, `offline_ml/`, `offline_ml/track_a/`, `offline_ml/track_b/`, `app/`, `app/components/`, and `tests/` so module imports resolve consistently in `pytest`, Colab CLI, and Streamlit.

#### 5. `./src/contracts/schemas.py` (Create)
*   **Type / Scope:** Frozen Data Contracts (Python 3.10+ Pydantic v2 with `ConfigDict(frozen=True)`)
*   **Proposed Changes:** Define the four core artifact schemas plus `val_calib_predictions.parquet` shared between `offline_ml/` and `app/`:
    *   Enums: `Modality` (`"clinical_photo"`, `"dermoscopic"`), `BinaryLabel` (`non_malignant = 0`, `malignant = 1`), `AugmentMode` (`"dermdiff"`, `"reweight_only"`), `CfMode` (`"fastdime_med"`, `"inpaint_fallback"`), `FstStratum` (`"I-II"`, `"III-IV"`, `"V-VI"`, `"III-VI"`, `"missing"`).
    *   `SplitRecord` (`splits_records.parquet` row): `sample_id: str`, `dataset_id: Literal["cleanpatrick", "pad_ufes_20", "isic_2018"]`, `split: Literal["train", "val_calib", "test", "debias_train", "external_ood"]`, `patient_or_cluster_id: str`, `y_true: Optional[int]`, `diagnostic_raw: str`, `fst_raw: Optional[str]`, `fst_stratum: FstStratum`, `biopsed: Optional[bool]`, `has_ruler_shortcut: Optional[bool]`, `image_relpath: str`.
    *   `SplitManifest` (`splits.json`): `created_at: str`, `seed: int`, `track_a_enabled: bool`, `track_b_cf_mode: CfMode`, `cleanpatrick_counts: dict[str, int]`, `pad_ufes_counts: dict[str, int]`, `isic_counts: dict[str, int]`, `zero_overlap_verified: bool`.
    *   `ModelEntry`: `model_id: str`, `modality: Modality`, `backbone: str`, `image_size: int`, `checkpoint_relpath: str`, `hf_repo_id: str`, `sha256: str`, `requires_live_cpu_inference: bool = False`, `augment_mode: Optional[AugmentMode] = None` (normalization constants live solely in `src/common/transforms.py`).
    *   `ModelBundleManifest` (`models_manifest.json`): `models: dict[str, ModelEntry]`.
    *   `ThresholdProfile` (embedded in `scorecards.json`): `base_model_id: str`, `calibration_method: Literal["joint_grid_search"]`, `calibration_split: Literal["val_calib"]`, `thresholds_by_stratum: dict[str, float]` (`I-II`, `III-IV`, `V-VI`), `global_threshold: float`.
    *   `AuditSampleRecord` (`audit_gallery.parquet` row, showcase-capped `<= 250`/track, `*_relpath` relative to `AUDIT_ARTIFACTS_DIR`): `sample_id: str`, `dataset_id: Literal["cleanpatrick", "pad_ufes_20", "isic_2018"]`, `modality: Modality`, `split: Literal["val_calib", "test", "external_ood"]` (`isic_audit_test` maps to `split="test"`; `PAD-UFES-20` rows store `"I-II" | "III-IV" | "V-VI" | "missing"`), `patient_or_cluster_id: str`, `y_true: Optional[int]`, `diagnostic_raw: str`, `fst_raw: Optional[str]`, `fst_stratum: FstStratum`, `biopsed: Optional[bool]`, `has_ruler_shortcut: Optional[bool]`, `image_relpath: str`, `baseline_prob: float`, `variant_prob: float`, `baseline_gradcam_relpath: str`, `variant_gradcam_relpath: str`, `fastdime_cf_relpath: Optional[str] = None`, `fastdime_diff_relpath: Optional[str] = None`.
    *   `ValCalibRecord` (`val_calib_predictions.parquet` row, covering 100% of `CleanPatrick` `val_calib`, `<50 KB`): `sample_id: str`, `y_true: int`, `fst_stratum: FstStratum`, `patient_or_cluster_id: str`, `baseline_prob: float`, `variant_prob: float`.
    *   `StratumMetricRecord`: `n: int`, `n_pos: int`, `tpr: float`, `tpr_clopper_ci: list[float]`, `tpr_boot_ci: list[float]`, `fpr: float`, `fpr_clopper_ci: list[float]`, `fpr_boot_ci: list[float]`, `calibrated_threshold: Optional[float] = None`.
    *   `TrackAPolicyScorecard`: `model_id: str`, `policy: Literal["global", "per_fst"]`, `dataset_subset: str`, `strata: dict[str, StratumMetricRecord]`, `eod: float`, `eod_boot_ci: list[float]`, `delta_fpr: float`, `delta_fpr_boot_ci: list[float]`, `equalized_odds_gap: float`, `equalized_odds_gap_boot_ci: list[float]`.
    *   `TrackBScorecard`: `cf_mode: CfMode`, `clean_acc: float`, `synthetic_ruler_acc: float`, `delta_acc_pair: float` (`clean_acc - synthetic_ruler_acc`), `delta_fpr_ruler: float`, `real_ruler_tpr_gap: float` (`real_ruler - clean`), `real_ruler_fpr_gap: float` (`real_ruler - clean`), `ood_distractor_acc_drop: float`, `cf_flip_rate: float`, `cf_l1: float`, `cf_lpips: float`.
    *   `EvaluationScorecard` (`scorecards.json`): `threshold_profiles: dict[str, ThresholdProfile]`, `track_a_metrics: dict[str, TrackAPolicyScorecard]` (keyed `"{model_id}:{policy}:{dataset_subset}"`), `ack_sensitivity: dict[str, float]` (keyed `"{model_id}:{policy}"`), `pad_qualitative_fst_v_vi: list[dict[str, Any]]`, `track_b_metrics: Optional[dict[str, TrackBScorecard]] = None`.
    *   Guard helper: `assert_modality(model_entry: ModelEntry, expected_modality: Modality) -> None` raising `ModalityMismatchError(ValueError)` on mismatch.

#### 6. `./src/common/datasets.py`, `./src/common/transforms.py`, `./src/common/explainability.py`, `./src/common/metrics.py`, and `./src/common/ruler_perturb.py` (Create)
*   **Type / Scope:** Shared Dataset Ingestion, Preprocessing, Grad-CAM, Fairness Math & Dermoscopic Artifact Utilities
*   **Proposed Changes:**
    *   `datasets.py`: Single-source raw ingestion helpers shared by `day1_spike.py` and `prepare_splits.py`: load `CleanPatrick` (`load_dataset("Digital-Dermatology/CleanPatrick", "Combined Annotations", split="test")`) left-joined on `md5hash` with `data/raw/fitzpatrick17k/fitzpatrick17k.csv` + `images/{md5hash}.jpg` (supplying `three_partition_label` and `label`), isolate `nd_clique < 0` or `NaN` rows as uncollapsed singletons before grouping `nd_clique >= 0` by `min(md5hash)`; resolve `PAD-UFES-20` `metadata.csv` + `imgs_part_1..3` paths; and parse `ISIC 2018 Task 3` + `ISIC2018_Task3_Training_LesionGroupings.csv` + OpenCV border-ruler heuristic mask detector.
    *   `transforms.py`: Export `IMAGENET_MEAN`, `IMAGENET_STD`, `get_base_resize_transform(size=224, crop_mode="center_crop" | "resize_only")` (`Resize((224, 224))` on `ISIC` so border rulers are preserved, `Resize(256)` + `CenterCrop(224)` on clinical images), `get_tensor_norm_transform()`, `get_eval_transform(...)`, and `get_train_transform(size=224, modality=...)` (omitting `ColorJitter` on dermatology images so skin-tone chromaticity is unaltered).
    *   `explainability.py`: `compute_gradcam(model, input_tensor, target_class=1) -> np.ndarray` using `with GradCAM(...) as cam:` (never inside `torch.no_grad()`) targeting the final ConvNeXt block (`model.stages[-1].blocks[-1]`) over 2-class CrossEntropy logits (`[0, 1]` `224x224` float32 heatmap).
    *   `metrics.py`: Implement `verify_disjoint_splits(...)`, `compute_binary_metrics(...) -> dict[str, float]` (`tpr`, `fpr`, `accuracy`, `specificity`, returning `float("nan")` on zero denominators), `compute_subgroup_fairness(...) -> dict[str, float]` (`EOD`, `delta_FPR`, `equalized_odds_gap`), `search_thresholds_joint(...)` (fitting $\tau_{\text{global}}$ via pooled Youden's J on `val_calib`, and searching discrete `0.05` steps across `[0.05..0.95]` — `19^3 = 6,859` vectorized NumPy triplets — over `(I-II, III-IV, V-VI)` minimizing `Equalized Odds Gap = max(EOD, delta_FPR)` subject to `TPR_g >= 0.70` and `specificity_g >= 0.70`, relaxing both floors together by `0.05` down to `0.50` if empty, and falling back to unconstrained `argmin max(EOD, delta_FPR)` tie-broken by minimum L1 distance to `(\tau_global, \tau_global, \tau_global)`), `clopper_pearson_ci`, and `patient_clustered_bootstrap_ci` (`NaN`-safe across zero-support draws).
    *   `ruler_perturb.py`: Implement deterministic `apply_synthetic_ruler(image_rgb, seed=42, position="bottom_right", scale=0.45, randomized=False) -> np.ndarray` (applied to `224x224` post-resize uint8 RGB images before `get_tensor_norm_transform()`) and `apply_ink_circle_probe(image_rgb, seed=42) -> np.ndarray` (an unseen out-of-distribution border ink-circle / vignette perturbation used strictly for held-out evaluation).

#### 7. `./tests/test_contracts.py` and `./tests/test_splits_and_metrics.py` (Create)
*   **Type / Scope:** Phase 1 Unit & Contract Tests
*   **Proposed Changes:**
    *   `test_contracts.py`: Assert Python 3.10+ Pydantic v2 frozen validation across `SplitManifest`, `SplitRecord`, `ModelBundleManifest`, `AuditSampleRecord` (flat scalar columns), `ValCalibRecord`, `ThresholdProfile` (inside `EvaluationScorecard`), invalid schema rejection, and `ModalityMismatchError` raised by `assert_modality`.
    *   `test_splits_and_metrics.py`: Test singleton `nd_clique < 0` preservation in `datasets.py`, `verify_disjoint_splits`, `compute_binary_metrics` zero-support `NaN` safety, `compute_subgroup_fairness` / `search_thresholds_joint` constraint + unconstrained fallback behavior, `clopper_pearson_ci`, `apply_synthetic_ruler` + `apply_ink_circle_probe` determinism on `224x224` RGB inputs, and `compute_gradcam` `[0, 1]` `224x224` shape over a 2-class model.

### Phase 2: Day-1/Day-2 Spikes, Raw Asset Acquisition & Split Generation

*   **Phase Gate:** `python offline_ml/track_a/day1_spike.py --config configs/pipeline.yaml --artifacts-dir ./artifacts`, `python offline_ml/track_a/prepare_splits.py --config configs/pipeline.yaml --artifacts-dir ./artifacts`, and `python offline_ml/track_b/day1_fastdime_check.py --artifacts-dir ./artifacts` complete with `zero_overlap_verified: true` in `./artifacts/splits.json`, `./artifacts/splits_records.parquet`, and `./artifacts/isic_cf_input.csv`.

#### 8. `./offline_ml/track_a/day1_spike.py` (Create)
*   **Type / Scope:** Day-1 / Day-2 Go/No-Go Verification Script (Track A, `DermDiff` & `ISIC` Asset Check)
*   **Proposed Changes:** Accept `--config` and `--artifacts-dir` CLI flags:
    *   Call `src/common/datasets.py` to load `CleanPatrick` (`"Combined Annotations"`, `split="test"`) left-joined on `md5hash` with `fitzpatrick17k.csv` + `images/{md5hash}.jpg`, apply clinical filtering and singleton-safe `nd_clique` collapse, and log decoded RGB yield and per-`FST` counts. If `< 50%` of images decode from the primary source, retry once via configured `fitzpatrick_backup_mirror` within a `1h` timebox; if still `< 50%` or post-filter `FST` V–VI `n_pos < 15`, record `track_a_enabled: false` in `day1_spike_report.json` and run as a Track-B-focused workbench.
    *   Verify `data/raw/pad_ufes_20/` (`metadata.csv` + `imgs_part_1..3` mapping `img_id -> relpath`).
    *   Run 10-step HF token auth + `diffusers==0.27.2` `train_text_to_image.py` (`CompVis/stable-diffusion-v1-4`, `--resolution=512 --gradient_checkpointing --train_batch_size=1 --gradient_accumulation_steps=4`) VRAM micro-benchmark on Colab Pro (`>= 24 GB`); set `dermdiff_feasible: false` (`reweight_only`) immediately if unavailable.
    *   Verify `ISIC 2018 Task 3` layout (`raw_isic_dir`: training images, ground truth CSV, `ISIC2018_Task3_Training_LesionGroupings.csv`) and `isic_ruler_shortcut_labels.csv` status (requesting from `ninwe@dtu.dk` on Day 1, or generating deterministic OpenCV border-ruler `heuristic_ruler_labels.csv` on Day 2: outer 20% border pixels with HSV `V < 60` covering `> 12%` of border area and connected-component aspect ratio `>= 4.0`, saved alongside a 30-image QA contact sheet), check `FastDiME_Med` split non-overlap, set `track_b_cf_mode`, and write `./artifacts/day1_spike_report.json`.

#### 9. `./offline_ml/track_a/prepare_splits.py` (Create)
*   **Type / Scope:** Unified Track A & Track B Split Manifest Generator
*   **Proposed Changes:** Accept `--config` / `--artifacts-dir` flags and implement `build_all_splits(config_path) -> SplitManifest`:
    *   `CleanPatrick` (skipped with `track_a_enabled: false` if Day-1 gate failed): Filter and collapse via `src/common/datasets.py`; run stratified `70/15/15` split (`train` / `val_calib` / `test`) across `(BinaryLabel, fitzpatrick)`—or reallocate to stratum-prevalence-preserving stratified `60/20/20` targeting `val_calib` `FST` V–VI `n_pos >= 30` if `70/15/15` falls short.
    *   `PAD-UFES-20`: Group by `patient_id`; separate primary `{BCC, SCC, MEL}` vs. `{NEV, SEK}` from `ACK` (730 rows); store `I-II`, `III-IV`, `V-VI`, or `missing` (`fitspatrick` NaN).
    *   `ISIC 2018 Task 3`: Map 7 classes (`Malignant = {MEL, BCC}`, `Non-Malignant = {NV, BKL, DF, VASC}`, `AKIEC` excluded), group by `lesion_id`, isolate `n=250` `isic_audit_test` (`173` real ruler-marked + `77` clean controls from `isic_ruler_shortcut_labels.csv` if verified disjoint from `FastDiME_Med` training splits, or dynamically `min(n_detected, 175)` heuristic ruler-marked + remainder stratified clean controls under `heuristic_ruler_labels.csv`), assign disjoint remaining lesions to `isic_debias_train` (verifying non-zero ruler presence in `isic_debias_train`), verify zero overlap via `verify_disjoint_splits`, and write `./artifacts/splits.json`, `./artifacts/splits_records.parquet`, and plain stdlib-readable `./artifacts/isic_cf_input.csv`.

### Phase 3: Track A Training, Calibration, Core UI & Days 9–10 Smoke Gate

*   **Phase Gate:** Track A checkpoints (`track_a_baseline.safetensors`, `track_a_augmented.safetensors`), `./artifacts/val_calib_predictions.parquet`, `./artifacts/audit_gallery_track_a.parquet`, `./artifacts/scorecards_track_a.json`, core `app/`, and showcase PNGs exported; `python offline_ml/merge_artifacts.py --mode track_a_only --artifacts-dir ./artifacts` + `AUDIT_ARTIFACTS_DIR=./artifacts pytest tests/test_app_smoke.py -v` pass on **Days 9–10**.

#### 10. `./offline_ml/track_a/augment_dermdiff.py` (Create)
*   **Type / Scope:** Track A Generative Minority Augmentation & Self-Audit
*   **Proposed Changes:** Accept `--config` / `--artifacts-dir` flags and implement `run_dermdiff_or_reweight(splits_path, config_path)` (skipping cleanly when `track_a_enabled == false`):
    *   If `augment_mode == "dermdiff"` and `day1_spike_report.json` reports `dermdiff_feasible: true`: export `CleanPatrick` `train` images as Hugging Face `ImageFolder` + `metadata.jsonl` (`{"file_name", "text"}`), run `accelerate launch --mixed_precision="fp16" train_text_to_image.py` (`diffusers==0.27.2`) on `CompVis/stable-diffusion-v1-4` (`--resolution=512 --gradient_checkpointing --train_batch_size=1 --gradient_accumulation_steps=4 --max_train_steps=3000`, `<= 6.0` GPU hours), sample `<= 2000` synthetic `FST` V–VI images (`"a clinical skin lesion photo of {diagnosis} on Fitzpatrick skin type {fst}"`, `safety_checker=None`, `num_inference_steps=30`, `guidance_scale=7.5`), resize `512->224`, write `./artifacts/dermdiff_manifest.parquet`, compute `KID` (`<= 0.05`) and full-`train` `FID` (`<= 50.0` against `CleanPatrick` `train` at `N=2000`), and write `./artifacts/dermdiff_report.json` (automatically flipping `effective_augment_mode` to `"reweight_only"` if runtime `> 6.0h`, `KID > 0.05`, or `FID > 50.0`).

#### 11. `./offline_ml/track_a/train_classifier.py`, `./offline_ml/track_a/calibrate_and_eval.py`, and `./offline_ml/merge_artifacts.py` (Create)
*   **Type / Scope:** Track A Training, Deterministic Calibration, Evaluation & Manifest Merger
*   **Proposed Changes:** Accept `--config` / `--artifacts-dir` CLI flags:
    *   `train_classifier.py`: If `track_a_enabled == true`, train 2-class `convnext_tiny` (`nn.CrossEntropyLoss`, `AdamW`, `lr=1e-4`, `weight_decay=1e-2`, cosine annealing, `epochs=15`, `batch_size=32`, early stopping via `val_auroc` on a stratified 10% holdout carved from `train`) for `track_a_baseline` and `track_a_augmented` (`dermdiff` synthetic images or `reweight_only` inverse-frequency `(BinaryLabel, FST)` sample weights capped at `5.0`), saving `.safetensors` (or pure `model.state_dict()`) to `./artifacts/checkpoints/`.
    *   `calibrate_and_eval.py`: Fit $\tau_{\text{global}}$ (pooled Youden's J) and `(I-II, III-IV, V-VI)` thresholds via `search_thresholds_joint(...)` on `CleanPatrick` `val_calib`; export `./artifacts/val_calib_predictions.parquet` over 100% of `val_calib` (`<50 KB`); evaluate 100% of `CleanPatrick` `test` and `PAD-UFES-20` (applying `I-II`/`III-IV`/`V-VI` per-row before pooling `III-VI`, mapping `"missing"` rows to `global_threshold` inside `pad_all_images` / `ack_sensitivity` while excluding `"missing"` from labeled subgroup denominators, reporting `All Images` vs. `Biopsy-Proven`, qualitative `n=11` `FST` V–VI records in `pad_qualitative_fst_v_vi`, and `ACK` call rate) into `./artifacts/scorecards_track_a.json` (with embedded `threshold_profiles`); and export `<= 250` flat `AuditSampleRecord` showcase rows with relative paths (`./artifacts/cache/images/` and `gradcam/`) into `./artifacts/audit_gallery_track_a.parquet`.
    *   `merge_artifacts.py`: Accept `--mode {track_a_only,full}` and `--artifacts-dir`, merging track outputs + SHA-256 digests into validated `./artifacts/models_manifest.json`, `./artifacts/audit_gallery.parquet`, `./artifacts/val_calib_predictions.parquet`, and `./artifacts/scorecards.json`.

#### 12. `./app/artifact_loader.py`, `./app/components/tab_clinical_fairness.py`, `./app/components/tab_dermoscopic_shortcuts.py`, `./app/streamlit_app.py`, `./tests/fixtures/`, and `./tests/test_app_smoke.py` (Create)
*   **Type / Scope:** Core Standalone Streamlit UI, Sample Fixtures & Integration Smoke Tests
*   **Proposed Changes:**
    *   `artifact_loader.py`: Load frozen manifests/parquets exclusively from local `os.getenv("AUDIT_ARTIFACTS_DIR", "./artifacts")` via `@st.cache_data` (zero runtime Hub network calls during startup), lazily load single 2-class PyTorch checkpoints via `@st.cache_resource(show_spinner=False)` keyed by `model_id` using `safetensors.torch.load_file` / `weights_only=True`, enforce `assert_modality()`, and render explicit error banners if manifests are missing.
    *   `tab_clinical_fairness.py`: Render a clean Track-A-disabled notice if `track_a_enabled == false`; otherwise render Tab 1 gallery selector (`CleanPatrick`, `PAD-UFES-20`), cached probabilities & Grad-CAMs, operating-mode selectors (`Baseline`, `Augmented/Reweighted`, `Global vs. Per-FST Thresholds`), interactive `val_calib` sliders recomputing `TPR`/`FPR`/`EOD`/`ΔFPR` directly from `val_calib_predictions.parquet` (100% of `val_calib` rows, within `<200ms`), locked `test` scorecards (dual Clopper–Pearson + bootstrap CIs), `n=11` `PAD-UFES-20` `FST` V–VI qualitative strip, and `ACK` sensitivity table.
    *   `tab_dermoscopic_shortcuts.py`: Render an explicit pending-artifacts banner when `track_b_metrics is None` (enabling `--mode track_a_only` Days 9–10 smoke checks to pass cleanly); when Track B artifacts exist, render `isic_audit_test` gallery, cached `Baseline ISIC` vs. `Counterfactual-Debiased ISIC` scores (`cf_mode`-aware), cached Grad-CAM vs. precomputed counterfactual + diff maps, and discrete interactive synthetic OpenCV ruler perturbation (`position` in `{"bottom_right", "bottom_left", "top_right", "top_left"}`, `scale` in `[0.20, 0.35, 0.50, 0.65]`, active `model_id`) cached via `@st.cache_data` calling `apply_synthetic_ruler` + `get_tensor_norm_transform` + single-model `compute_gradcam` on CPU (`<2s` target).
    *   `streamlit_app.py`: Call `torch.set_num_threads(2)`, configure two-tab shell, persistent non-diagnostic research header, and license attribution footer.
    *   `./tests/fixtures/` & `./tests/test_app_smoke.py`: Synthetic fixtures (`checkpoints/`, `splits.json`, `models_manifest.json`, `val_calib_predictions.parquet`, `audit_gallery.parquet`, `scorecards.json`, sample PNGs); `test_app_smoke.py` reads `AUDIT_ARTIFACTS_DIR` (defaulting to `./tests/fixtures/` in CI, pointed at `./artifacts/` on Days 9–10) using `streamlit.testing.v1.AppTest` (`streamlit>=1.43.0`) to verify both tabs render cleanly, `sys.modules` excludes `diffusers`/`guided_diffusion`/`fastapi`, and Tab 2 discrete ruler perturbation updates predictions.

### Phase 4: Hybrid Track B Pipeline (`FastDiME_Med` / `inpaint_fallback` + PyTorch 2.x Debiasing)

*   **Phase Gate:** Track B checkpoints (`track_b_baseline.safetensors`, `track_b_debiased.safetensors`), `./artifacts/cache/fastdime/*.png`, `./artifacts/scorecards_track_b.json`, showcase PNGs, and full `merge_artifacts.py --mode full` outputs (`models_manifest.json`, `audit_gallery.parquet`, `val_calib_predictions.parquet`, `scorecards.json`) exported and verified loadable without `guided-diffusion`.

#### 13. `./offline_ml/track_b/` Scripts (`day1_fastdime_check.py` & `precompute_counterfactuals.py` in Python 3.9/2.x; `train_baseline_isic.py` & `train_debiased_isic.py` in PyTorch 2.x) (Create)
*   **Type / Scope:** Track B Precomputation, Classifier Training & Randomized Distractor Debiasing
*   **Proposed Changes:** Accept `--config` / `--artifacts-dir` flags across training scripts and `--artifacts-dir` on standalone workers reading `./artifacts/isic_cf_input.csv` via stdlib `csv`:
    *   `day1_fastdime_check.py` *(Python 3.9 standalone worker)*: Clone `external/FastDiME_Med`, download Drive archive (`1aEE39QoYiNTU8puuIeclLPOWgIOZ-86N` -> `./pretrained_models/`), verify `isic_audit_test` disjointness vs. `FastDiME_Med` training splits, stage empty `./datasets/isic/train/` dirs + populated `./datasets/isic/test/{shortcuts,non-shortcuts}/`, override `config_cf.py`, and run 1 counterfactual pass; set `track_b_cf_mode: "inpaint_fallback"` in `day1_spike_report.json` immediately on any failure.
    *   `precompute_counterfactuals.py` *(Python 3.9 for `"fastdime_med"` or PyTorch 2.x for `"inpaint_fallback"`)*: Read `isic_cf_input.csv`; in `"fastdime_med"` mode wrap `FastDiME_Med` (`FastDiME-2+` 2-step gradient guidance masked counterfactuals, `tau=160` partial-noise horizon, `tau_w=80` mask warmup, `rescale_t=False`) in UNet native-resolution resize adapters (`128/256 <-> 224`), or in `"inpaint_fallback"` mode apply `cv2.inpaint(..., cv2.INPAINT_TELEA)` over detected border-ruler masks; compute `{sample_id}_diff.png = normalize(|cf - orig|)` (copying clean controls as identity) and export `./artifacts/cache/fastdime/{sample_id}_cf.png` and `{sample_id}_diff.png`.
    *   `train_baseline_isic.py` *(PyTorch 2.x worker)*: Train 2-class `track_b_baseline` (`convnext_tiny`, `nn.CrossEntropyLoss`, `AdamW`, `lr=1e-4`, `epochs=15`, `batch_size=32`, `85/15` lesion-grouped train/val split on `isic_debias_train`, `get_base_resize_transform(224, "resize_only")`, asserting non-zero real ruler signal in `isic_debias_train`) -> `./artifacts/checkpoints/track_b_baseline.safetensors`.
    *   `train_debiased_isic.py` *(PyTorch 2.x worker)*: Fine-tune `track_b_baseline` on `isic_debias_train` with randomized `apply_synthetic_ruler(..., randomized=True)` (`p=0.5`, `epochs=15`, `batch_size=32`, `lr=1e-4`, `85/15` lesion-grouped split) -> `track_b_debiased.safetensors`; score counterfactuals (`cf_flip_rate`, `cf_l1`, `cf_lpips` averaged strictly over `has_ruler_shortcut == True`), held-out `apply_synthetic_ruler` (`clean_acc - synthetic_ruler_acc`, `delta_fpr_ruler`), `y_true`-stratified `real_ruler_tpr_gap` / `real_ruler_fpr_gap`, and unseen OOD `apply_ink_circle_probe` (`ood_distractor_acc_drop`); export flat `AuditSampleRecord` rows + showcase PNGs to `audit_gallery_track_b.parquet` and `scorecards_track_b.json`; invoke `merge_artifacts.py --mode full`.

### Phase 5: Deployment Container, Latency Verification & Polish

*   **Phase Gate:** `ruff check src offline_ml app tests`, `pytest tests/ -v`, latency benchmark, and Docker HTTP 200 + peak RAM (`<= 4 GB`) checks all pass.

#### 14. `./Dockerfile` (Create)
*   **Type / Scope:** Single-Container Deployment (Hugging Face Spaces CPU Basic 16 GB RAM)
*   **Proposed Changes:** Start from `FROM python:3.10-slim`, install required OpenCV OS libs (`libglib2.0-0`, `libgl1`), install CPU-only PyTorch wheels (`--extra-index-url https://download.pytorch.org/whl/cpu`) alongside minimum-bounded `./requirements-app.txt`, copy `./src/`, `./app/`, and `./artifacts/`, add build args `ARG PREFETCH_HF_WEIGHTS=1` + `ARG HF_REPO_ID` that prefetch **only** `ModelEntry.requires_live_cpu_inference == True` (`track_b_*`) weights into `./artifacts/checkpoints/` verified by SHA-256 against `models_manifest.json` (or `cp -r` pre-downloaded weights before final Space push), expose port `7860`, and run `streamlit run app/streamlit_app.py --server.port 7860 --server.address 0.0.0.0 --server.headless=true`.

#### 15. `./tests/benchmark_latency.py` (Create)
*   **Type / Scope:** UI & CPU Perturbation Latency Verification Script
*   **Proposed Changes:** Read `AUDIT_ARTIFACTS_DIR` (default `./artifacts` or `./tests/fixtures`), benchmark via `time.perf_counter()` across 10 runs asserting `<200ms` median for Tab 1 `val_calib_predictions.parquet` slider recalculation + gallery lookup and `<2s` median for single-model Tab 2 discrete `apply_synthetic_ruler` + `compute_gradcam` CPU inference.

### Verification Plan

*   **Static Analysis & Linting:** `ruff check src offline_ml app tests`
*   **Phase 1 Unit & Schema Tests:** `pytest tests/test_contracts.py tests/test_splits_and_metrics.py -v`
*   **Days 9–10 Early Integration Smoke Check:** `python offline_ml/merge_artifacts.py --mode track_a_only --artifacts-dir ./artifacts && AUDIT_ARTIFACTS_DIR=./artifacts pytest tests/test_app_smoke.py -v`
*   **Phase 5 Full Test Suite:** `pytest tests/ -v`
*   **Latency Benchmark Script (UI & CPU Perturbation):** `AUDIT_ARTIFACTS_DIR=./artifacts python tests/benchmark_latency.py`
*   **Offline Pipeline Integration Gates (Colab Pro):**
    *   `python offline_ml/track_a/day1_spike.py --config configs/pipeline.yaml --artifacts-dir ./artifacts` and `python offline_ml/track_b/day1_fastdime_check.py --artifacts-dir ./artifacts`
    *   `python offline_ml/track_a/prepare_splits.py --config configs/pipeline.yaml --artifacts-dir ./artifacts` (verifying `zero_overlap_verified: true` in `./artifacts/splits.json`, `./artifacts/splits_records.parquet`, and `./artifacts/isic_cf_input.csv`)
    *   `python offline_ml/merge_artifacts.py --mode full --artifacts-dir ./artifacts` (verifying Day-14 frozen contracts)
*   **Container Build, Run & Memory Peak Check:** `docker build -t derm-audit-workbench . && docker run -d --name derm-test -p 7860:7860 derm-audit-workbench`, verify HTTP 200 on `http://localhost:7860/_stcore/health`, exercise Tab 2 once, and confirm peak container RAM `<= 4 GB` via Docker memory telemetry.

--------------------------------------------------------------------------------

<!-- Provenance: Indicates structural drafting via Elephant-Goldfish Model (EGM). -->

*Drafted with Elephant-Goldfish Model (EGM)*

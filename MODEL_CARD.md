# Model Card: Dermatology Fairness & Counterfactual Auditing Checkpoints

## Intended Use
* **Primary Purpose:** Academic research and educational model auditing (undergraduate deep learning capstone) studying:
  * Demographic Equal Opportunity / False-Positive Rate disparities across Fitzpatrick Skin Types (`FST` I–VI) on clinical lesion photographs (**Track A**).
  * Spurious dermoscopic ruler/marker reliance exposed by precomputed diffusion counterfactuals (`FastDiME_Med` or OpenCV Telea fallback) vs. Grad-CAM overlays (**Track B**).
* **Prohibited Uses:** Strictly **prohibited** from clinical diagnosis, dermatological screening, patient triage, or treatment decision-making. Track A generative variants built with `CompVis/stable-diffusion-v1-4` are additionally bound by `CreativeML Open RAIL-M` use-based restrictions.

## Training & Evaluation Data Boundaries
* **Track A (`clinical_photo`):** `Digital-Dermatology/CleanPatrick` (16,574 rows left-joined on `md5hash` with `Fitzpatrick17k`, deduplicated by `nd_clique >= 0` with `nd_clique < 0`/NaN preserved as singletons, `actinic keratosis` and `non-neoplastic` excluded) plus external evaluation on patient-grouped `PAD-UFES-20`.
* **Track B (`dermoscopic`):** Lesion-grouped `ISIC 2018 Task 3` (`{MEL, BCC}` vs. `{NV, BKL, DF, VASC}`, `AKIEC` excluded).

## Known Limitations & Confounders
* **PAD-UFES-20 `FST` V–VI Sample Scarcity (`n=11`):** `PAD-UFES-20` includes only `n=10` `FST` V and `n=1` `FST` VI rows; these are reported only as qualitative case inspection and inside pooled `FST` III–VI comparisons, never as standalone headline statistical fairness rates.
* **PAD-UFES-20 Missing-`FST` Biopsy Confounding (`804` rows):** Missing `FST` annotations are heavily concentrated in non-biopsied benign lesions (dropping missing rows shifts malignant prevalence from ~47.4% to ~72.9%). Aggregate `All Images` vs. `Biopsy-Proven` subsets are reported side-by-side, with missing-`FST` rows evaluated under `global_threshold` while excluded from labeled `FST` denominators.
* **Non-Interchangeable Modalities:** Clinical and dermoscopic checkpoints are separated via `ModalityMismatchError` guards and must never be applied across domains.

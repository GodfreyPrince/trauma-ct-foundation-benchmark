# Frozen 3D CT Foundation Features for Abdominal Trauma Triage: A Patient-Level Benchmark of Vision-Language and Self-Supervised Models Across 3,147 Patients

**Project 4 · 3D Abdominal Trauma CT Foundation Model Benchmark**  
**Report date:** 31 December 2026 (full cohort 30 December 2026; matched 3-way update 31 December 2026)  
**Data freeze / JSON generation:** full cohort `2026-12-30T23:06:01Z` (`results/full/p4_eval_full.json`); matched 3-way 500-patient showdown `2026-12-31T11:17:12Z` (`results/threeway_500/p4_eval_3way_500.json`)  
**Design:** Retrospective, internal five-fold patient-level benchmark on the RSNA 2023 abdominal trauma training cohort mirror; full-cohort comparison (3,147 patients) plus a deterministic stratified matched 500-patient three-way showdown including Pillar0  
**Clinical status:** Research evaluation only. No prospective deployment, external-site validation or clinical-benefit claim.

---

## Abstract

**Objective.** Test whether general-purpose 3D CT foundation models can recognize abdominal trauma on a fixed five-fold patient-level benchmark without training any 3D encoder, and compare (i) zero-shot vision-language prompting, (ii) frozen linear probes on vision-language features (Merlin, 2,048-D), self-supervised features (CT-FM, 512-D), their concatenated fusion (2,560-D), and—in a matched 500-patient three-way showdown—Pillar0 (1,152-D) and a 3,712-D three-way fusion, (iii) few-shot labeling efficiency, and (iv) a retrospective single-reader worklist queue simulation.

**Methods.** The primary full-cohort benchmark included 3,147 patients and 4,711 3D CT series (90.09 GiB) from the public RSNA 2023 abdominal trauma training mirror, in 2 × 2 × 3 mm float32 NIfTI format. Patients were split into five outer folds by iterative multilabel stratification (seed 2026; fold sizes 630/630/629/629/629). Frozen linear probes (L2 logistic regression, inner-CV-tuned C) were fit within each outer training fold; Merlin zero-shot used 10 frozen positive/negative prompt pairs per target and the 512-D paired contrastive tower. Uncertainty was estimated with 2,000 patient-cluster bootstrap replicates within folds (seed 2026), shared across models and prompts. Pillar0 (YalaLab/Pillar0-AbdomenCT) initially failed preflight under `transformers 5.27.1` (`CLIPMultimodalAtlas` has no attribute `all_tied_weights_keys`); pinning `transformers==4.55.2` resolved the incompatibility, loading the model with 0 missing/unexpected keys (93.1M parameters, 1,152-D features). Pillar0 was therefore evaluated in a deterministic stratified matched subset of 500 patients / 749 series (100 patients per fold) against Merlin and CT-FM, with a 3,712-D three-way fusion, under the same probe and 2,000-replicate bootstrap protocol.

**Results.** On the full 3,147-patient cohort, frozen Merlin probes achieved patient-level AUROC 0.853 (95% CI 0.830–0.875) for high-grade solid-organ injury, 0.822 (0.773–0.867) for bowel, 0.808 (0.783–0.831) for spleen, 0.801 (0.776–0.826) for liver, 0.794 (0.756–0.827) for kidney, 0.777 (0.758–0.796) for any injury, and 0.671 (0.632–0.710) for active extravasation. CT-FM probes were lower on all seven endpoints (0.589–0.711 AUROC); paired Merlin − CT-FM differences ranged from +0.066 (95% CI 0.044–0.088) for any injury to +0.214 (0.181–0.247) for high-grade solid-organ injury. Merlin zero-shot ensemble AUROC ranged 0.5965–0.7002 across six endpoints (high-grade not prompted). Ten clinically equivalent prompt pairs varied widely: prompt-level AUROC SD 0.047–0.128, widest on bowel (AUROC range 0.448–0.727; 87.2% of patients changed margin sign across phrasings). In few-shot prefixes, only the full ~2,518 training labels brought four of five key targets within 0.02 AP of the full-data result (any injury qualified at N = 200). In the base retrospective queue simulation (6 scans/hour, 8-minute read), Merlin prioritization reduced median wait for active-extravasation-positive patients from 10.43 to 5.37 minutes (bootstrap 95% CI 4.89–5.50 for the prioritized median), but p90 waited 38.54 versus 39.94 minutes; a dedicated high-grade solid-organ fusion probe reduced high-grade p90 from 40.26 to 21.86 minutes. In stress scenarios, median waits improved while p90 did not (and rose by 3.9 minutes at 4 scans/hour with 12-minute reads). Reported full-cohort compute cost was approximately $8.62 on one A100-80GB GPU. In the matched 500-patient three-way showdown, endpoint leaders split by organ: Pillar0 reached 0.887 (0.850–0.923) for high-grade solid-organ injury versus Merlin 0.768 (0.704–0.837; Pillar0 − Merlin +0.118, 95% CI 0.047–0.187) and 0.688 (0.600–0.770) for active extravasation versus Merlin 0.607 (0.499–0.713; +0.082, −0.014 to +0.180); Merlin remained best for bowel at 0.830 (0.726–0.923) versus Pillar0 0.593 (0.438–0.759; +0.237, 0.145–0.320); and 3,712-D fusion was point-best for liver (0.778, 0.693–0.859) and spleen (0.816, 0.766–0.867), although every fusion-versus-best-single interval included zero. CT-FM was weakest on this subset (AUROC 0.314–0.671). Zero-shot ensemble AUROC on the matched subset ranged 0.631–0.743 across six endpoints, with prompt-level SD 0.049–0.105.

**Conclusions.** Frozen linear probes on 3D CT foundation features are a strong, inexpensive baseline for abdominal trauma labels, whereas zero-shot prompting is fragile to wording and substantially weaker. On a matched 500-patient subset, adding Pillar0 changed the ranking in an organ-specific way: Pillar0 led high-grade solid-organ and active extravasation, Merlin led bowel, and three-way fusion was point-best only for liver and spleen with no significant paired gains. Active extravasation remains unresolved overall (full-cohort best AUROC 0.671; matched-subset Pillar0 0.688). The benchmark is internal and retrospective; external-site validation, resolution-restored imaging and a full-cohort Pillar0 evaluation remain future work.

---

## 1. Introduction

Abdominal trauma CT triage requires rapid recognition of injuries that change management: active contrast extravasation, high-grade solid-organ injury, bowel injury and their combinations. 3D CT foundation models promise transferable representations that might support such tasks with minimal task-specific training. Yet two different claims are often conflated: (a) that a pretrained model can *zero-shot* rank a trauma endpoint from text–image similarity, and (b) that its frozen features are linearly separable by a simple supervised probe. The first is appealing operationally (no labels), but depends on prompt wording; the second requires labels, but is cheap and usually stronger.

This project benchmarks both claims on the full labelled RSNA 2023 abdominal trauma training cohort (3,147 patients, 4,711 series) with a fixed patient-level protocol. We compare a vision-language model (Merlin; 2,048-D pre-projection image features, with a paired 512-D contrastive tower for zero-shot) against a self-supervised 3D CT model (CT-FM; 512-D features) and their concatenated fusion (2,560-D). We evaluate seven endpoints, audit prompt sensitivity across ten clinically equivalent phrasings, measure few-shot labeling efficiency, and run a prespecified retrospective single-reader queue simulation. A third model, Pillar0, initially could not be loaded because of a `transformers 5.27.1` incompatibility discovered at preflight; pinning `transformers==4.55.2` resolved the load cleanly (0 missing keys, 93.1M parameters), which enabled a matched 500-patient three-way showdown (Pillar0 vs Merlin vs CT-FM, plus a 3,712-D three-way fusion) on a deterministic stratified subset of the same cohort.

The main findings reverse the usual ordering of model claims on this dataset: zero-shot prompting is near the low end of usable discrimination and highly wording-dependent, while a frozen linear probe on the same Merlin features reaches 0.853 AUROC for high-grade solid-organ injury and beats CT-FM by +0.07 to +0.21 AUROC on every endpoint. The matched three-way showdown adds an organ-level complementarity result: Pillar0 is point-best for high-grade solid-organ injury (0.887 vs Merlin 0.768) and active extravasation (0.688 vs 0.607), Merlin is point-best for bowel (0.830 vs Pillar0 0.593), and three-way fusion is point-best for liver (0.778) and spleen (0.816), with paired intervals that mostly include zero. Active extravasation remains difficult for all approaches (full-cohort best AUROC 0.671; matched-subset Pillar0 0.688).

---

## 2. Methods

### 2.1 Cohort, labels and image fidelity

The primary source was the pinned RSNA 2023 abdominal trauma training mirror `jherng/rsna-2023-abdominal-trauma-detection` at revision `48c87c494631745bd5735db31fe17aa3860a1aca`. All **3,147** patients and **4,711** expected NIfTI volume paths matched the manifest; proportions were **1,583** single-series patients and **1,564** dual-series patients. The volumes total **96,729,045,025 compressed bytes (90.09 GiB)**; the 206 segmentation masks were excluded. Each series is stored as a gzip-compressed NIfTI-1 float32 volume with **2 × 2 × 3 mm** voxel spacing (as verified in the protocol audit and `results/p4_feasibility.json`). No native-resolution DICOM re-export or paired HU fidelity validation was performed in this run, so all results apply to this resampled public mirror.

Labels were counted directly from the cohort manifest. Low- or high-grade solid-organ injury counted as positive for the organ-level injury target; co-injury was allowed; negatives are target-negative, not necessarily healthy. The composite **high-grade solid-organ** endpoint is the union of `liver_high`, `kidney_high` and `spleen_high`. Table 1 lists the counts.

**Table 1. Evaluable cohort and endpoint prevalence (all patients, n = 3,147).**

| Target | Patients | Positives | Prevalence |
|---|---:|---:|---:|
| High-grade solid-organ | 3,147 | 264 | 8.4% |
| Bowel | 3,147 | 64 | 2.0% |
| Spleen | 3,147 | 354 | 11.2% |
| Liver | 3,147 | 321 | 10.2% |
| Kidney | 3,147 | 182 | 5.8% |
| Any injury | 3,147 | 855 | 27.2% |
| Active extravasation | 3,147 | 200 | 6.4% |

The protocol audit reported 200 (6.36%) extravasation, 64 (2.03%) bowel, 321 liver (259 low / 62 high), 182 kidney (115 / 67), 354 spleen (199 / 155), and 855 any-injury positives. Patients were split into five outer folds by iterative multilabel stratification (seed 2026) on the five injury indicators and series count: fold sizes **630 / 630 / 629 / 629 / 629**, with zero patient overlap.

For the matched three-way showdown after Pillar0 became loadable, a deterministic stratified subset of **500 patients (749 series; 100 patients per fold)** was drawn from the same five folds before extraction (`configs/cohort_500.csv`, generated with seed 2026). Allocation was proportional to any-injury/extravasation/bowel strata with at least one bowel-positive and one extravasation-positive patient per fold where available. All three models and the three-way fusion were evaluated on exactly this same manifest.

**Table 1b. Matched 500-patient three-way cohort (n = 500; 749 series; 100 patients per fold).**

| Target | Patients | Positives | Prevalence |
|---|---:|---:|---:|
| High-grade solid-organ | 500 | 46 | 9.2% |
| Bowel | 500 | 10 | 2.0% |
| Spleen | 500 | 46 | 9.2% |
| Liver | 500 | 54 | 10.8% |
| Kidney | 500 | 28 | 5.6% |
| Any injury | 500 | 137 | 27.4% |
| Active extravasation | 500 | 33 | 6.6% |

### 2.2 Patient-level aggregation and evaluation

One patient contributed one prediction per target. Each series embedding was L2-normalized, averaged within patient, and L2-normalized again; the same patient representation was used for both zero-shot margins and linear probes. Zero-shot scoring used the maximum over a patient's series of each prompt-pair margin, then the unweighted mean of the ten prompt-pair margins. Primary metrics were AUROC and average precision (AP, non-interpolated AUPRC). For trained probes, results are patient-count-weighted outer-fold metrics; zero-shot results are pooled patient metrics. Brier score and 10-equal-width-bin expected calibration error (ECE) were computed for probe probabilities; raw cosine margins were not treated as probabilities. All CIs are percentile 95% patient-cluster bootstrap intervals from **2,000 replicates (seed 2026)**, resampling whole patients within outer folds with indices shared across models, targets and prompts. The matched 500-patient three-way cohort used the identical aggregation, probe-tuning and bootstrap protocol, with bootstrap indices shared across the four feature sets.

### 2.3 Foundation-model feature extraction and Pillar0 preflight

- **Merlin** (`stanfordmimi/Merlin`, revision `66dd0758`): MONAI pipeline with RAS orientation, linear 1.5 × 1.5 × 3 mm resampling, clip −1000…1000 HU, scaling to [0,1], zero-pad/center-crop to 224 × 224 × 160. The 2,048-D pre-projection pooled features were captured from the image encoder; zero-shot margins used the paired 512-D contrastive image/text outputs and the Clinical-Longformer text encoder. All 3,147 patients had complete 2,048-D features (`n_complete_patients = 3147`, zero missing series).
- **CT-FM** (`lighter-zoo`): SPL orientation and its native preprocessing; 512-D image features. All 3,147 patients had complete 512-D features.
- **Fusion (full cohort):** concatenation of L2-normalized patient embeddings from Merlin 2,048-D and CT-FM 512-D = 2,560-D.
- **Pillar0** (`YalaLab/Pillar0-AbdomenCT`, revision `d73d111b`): Atlas vision encoder (93.1M parameters, `CLIPMultimodalAtlas`) producing a 1,152-D L2-normalized global embedding. Preprocessing used the documented RAVE/RATE adapter: canonical RAS, cranial-to-caudal depth order, linear resampling to 1.25 mm isotropic, center crop/pad to 384³, 11 RAVE CT windows (lung, mediastinum, abdomen, liver, bone, brain, subdural, stroke, temporal_bone, soft_tissue, minmax), `apply_normalization=false`, bf16 forward via `extract_vision_feats({'abdomen_ct': x})`. The adapter is a documented reconstruction from RAVE + RATE source, not proven training equivalence. Under `transformers 5.27.1` the preflight failed with `AttributeError("'CLIPMultimodalAtlas' object has no attribute 'all_tied_weights_keys'")`; pinning **`transformers==4.55.2`** resolved the incompatibility (with `torch 2.15.0+cu132`, `timm 1.0.32`, `einops 0.8.2`, `huggingface_hub 0.36.2`). The model loaded on one A100-80GB in 5.47 s with **0 missing keys, 0 unexpected keys and 0 mismatched keys**; all 500 patients / 749 series in the matched subset had complete 1,152-D features (0 missing series).
- **Three-way fusion:** concatenation of L2-normalized patient embeddings from Merlin 2,048-D + CT-FM 512-D + Pillar0 1,152-D = **3,712-D**; used only in the matched 500-patient showdown. The full-cohort fusion remains the 2,560-D Merlin + CT-FM concatenation.

### 2.4 Zero-shot prompt bank

For each of six targets (extravasation, bowel, liver, kidney, spleen, any injury), ten matched positive/negative report phrases were frozen before scoring, for 120 texts total. The matched 500-patient three-way cohort reused the same frozen prompt bank and scoring rule. For each pair, the margin was cosine(image, positive) minus cosine(image, negative); the ten margins were averaged without sign tuning, temperature tuning or wording selection against outcomes. High-grade solid-organ injury is a composite endpoint and was not prompted zero-shot. Prompt sensitivity was summarised by the mean, SD, range, minimum, maximum and pairwise Spearman correlations of the ten per-prompt AUROCs and APs, and by the fraction of patients whose margin changed sign across phrasings.

The ten phrase templates were: X is present / X is absent; CT shows X / CT shows no X; There is evidence of X / There is no evidence of X; Findings demonstrate X / Findings do not demonstrate X; X is seen / X is not seen; The scan reveals X / The scan reveals no X; X is identified / X is not identified; Imaging confirms X / Imaging shows no evidence of X; Impression: X / Impression: no X; X is visible on this examination / X is not visible on this examination. X was substituted with *active abdominal contrast extravasation*, *traumatic bowel injury*, *traumatic liver injury*, *traumatic kidney injury*, *traumatic splenic injury* or *acute traumatic abdominal injury*.

### 2.5 Frozen linear probes

Within each outer fold, features were standardized using training-fold statistics only, then an unweighted L2 logistic regression (`C=1` default grid with inner 3-fold cross-validation for the primary probes) was fit to each target. No encoder weights were updated. The same patient representations were used across models; the primary full-cohort probe contrast was Merlin 2,048-D versus CT-FM 512-D versus fusion 2,560-D. The matched 500-patient three-way showdown applied the identical pipeline to Merlin 2,048-D, CT-FM 512-D, Pillar0 1,152-D and the 3,712-D three-way fusion. AUROC and AP are reported with 2,000-replicate bootstrap CIs; Brier and ECE are computed on pooled out-of-fold probabilities.

### 2.6 Few-shot labeling efficiency

Within each outer training fold, nested patient prefixes of N = 20, 50, 100, 200 and all available training patients (~2,518 per fold) were drawn using seeded patient permutations shared across models and targets. Per target and prefix, a prefix-only standardizer and fixed `C=1` L2 logistic regression were fit; encoders were frozen. One-class training draws were assigned constant probability `(positives + 1)/(N + 2)` and retained, not redrawn. The protocol specified 30 permutations per fold; the stored run contains **15 draw records per fold (75 fold-draws per N)** — this deviation is reported in Section 5. Catch-up was defined as the smallest tested N whose mean AP was within 0.02 of the full-data value at that and every larger N; the 95%-of-peak analysis used the smallest N whose mean AUROC was at least 95% of the full-data mean AUROC.

### 2.7 Retrospective queue simulation

A single-reader queue was simulated with Poisson arrivals, 2,000 arrivals per stream, first 200 exams discarded as warm-up, and fixed read durations. In the base scenario (6 scans/hour, 8-minute read, 80% utilization), scores became available 1 minute after arrival. At each free-reader time, the oldest exam waiting ≥60 minutes was read first; otherwise the highest-scoring available exam was read (FIFO ties). No future information or true labels were used. Base simulation used **500 streams per fold × 5 folds = 2,500 streams**; stress simulations used 200 streams per fold × 5 folds = 1,000 streams. Policies were FIFO, Merlin zero-shot extravasation, Merlin/CT-FM/fusion extravasation probes, and the high-grade solid-organ fusion probe. Base point estimates come from the base run; the base bootstrap uses **200 replicates × 5 panel streams per fold** (protocol specified 2,000 replicates), with percentile intervals. Stress intervals in Figure 3 use ±1.96 × between-stream Monte Carlo SE because bootstrap intervals were not computed for stress scenarios. Reported quantities are arrival-to-read-start mean, median, p90, proportion waiting >30 and >60 minutes, and paired changes versus FIFO. **This is a retrospective queue simulation, not observed ER wait times, reader behavior, patient outcomes or clinical benefit.**

### 2.8 Matched three-way 500-patient showdown

To compare Pillar0 against Merlin and CT-FM under identical conditions once the preflight was resolved, all four feature sets (Merlin 2,048-D, CT-FM 512-D, Pillar0 1,152-D and the concatenated 3,712-D fusion) were evaluated on the same deterministic stratified 500-patient / 749-series subset (`configs/cohort_500.csv`, 100 patients per outer fold) using the same frozen-probe, inner-CV tuning and 2,000-replicate patient-bootstrap protocol (seed 2026) with shared indices. Zero-shot and few-shot outputs were also recorded on the subset (few-shot: 15 seeded draws per fold, fixed C = 1), and a secondary queue simulation used 300 streams per fold and a 100-replicate bootstrap; the primary three-way analysis is the probe AUROC/AP table and paired-difference contrasts. Because the subset is smaller and each fold trains on ~400 rather than ~2,518 patients, its absolute AUROCs are not directly comparable to the full-cohort benchmark; every contrast in Section 3.6 is computed within the matched subset.

### 2.9 Software and cost

Features were extracted in a single full-cohort GPU run; all evaluation steps (probes, zero-shot, bootstrap, few-shot, queue simulation) ran on the same run and produced `results/full/p4_eval_full.json` in **986.76 seconds** of evaluation wall time. Reported full-cohort compute cost was approximately **$8.62 on one A100-80GB GPU** (operational run accounting; this figure is not stored inside the JSON). The matched 3-way 500-patient evaluation produced `results/threeway_500/p4_eval_3way_500.json` in **455.1 seconds** of wall time. Analysis used Python 3.12, NumPy, SciPy and scikit-learn.

---

## 3. Results

### 3.1 Frozen linear probes strongly outperform zero-shot and CT-FM

Table 2 gives the primary probe results for all seven endpoints. Merlin had the highest point estimate for high-grade solid-organ (0.853), bowel (0.822) and liver (0.801); fusion was marginally higher for spleen (0.814 vs 0.808), kidney (0.799 vs 0.794), any injury (0.789 vs 0.777) and active extravasation (0.673 vs 0.671), but paired differences were small and none excluded zero except any injury, which favoured fusion (Table 4). Relative to CT-FM, Merlin's probe was higher on every endpoint, with paired ΔAUROC from **+0.066 (95% CI 0.044–0.088)** for any injury to **+0.214 (0.181–0.247)** for high-grade solid-organ injury (all paired CIs excluded zero; Table 4).

**Table 2. Frozen linear probe performance by target and feature set (fold-weighted point estimates, 95% patient-bootstrap CIs, 2,000 replicates).**

| Target | Merlin AUROC (95% CI) | CT-FM AUROC (95% CI) | Fusion AUROC (95% CI) | Merlin AP (95% CI) | CT-FM AP (95% CI) | Fusion AP (95% CI) | ΔAUROC Merlin − CT-FM (95% CI) |
|---|---|---|---|---|---|---|---|
| High-grade solid-organ | 0.853 (0.830–0.875) | 0.638 (0.609–0.669) | 0.849 (0.826–0.871) | 0.403 (0.360–0.475) | 0.132 (0.117–0.165) | 0.392 (0.348–0.464) | +0.214 (0.181–0.247) |
| Bowel | 0.822 (0.773–0.867) | 0.676 (0.600–0.748) | 0.808 (0.753–0.860) | 0.143 (0.101–0.244) | 0.088 (0.050–0.161) | 0.134 (0.095–0.229) | +0.146 (0.074–0.222) |
| Spleen | 0.808 (0.783–0.831) | 0.689 (0.662–0.715) | 0.814 (0.790–0.838) | 0.401 (0.362–0.466) | 0.238 (0.211–0.290) | 0.418 (0.378–0.483) | +0.118 (0.085–0.148) |
| Liver | 0.801 (0.776–0.826) | 0.709 (0.679–0.738) | 0.800 (0.775–0.825) | 0.412 (0.365–0.471) | 0.231 (0.203–0.281) | 0.401 (0.357–0.458) | +0.092 (0.062–0.124) |
| Kidney | 0.794 (0.756–0.827) | 0.609 (0.568–0.650) | 0.799 (0.763–0.829) | 0.227 (0.193–0.300) | 0.093 (0.081–0.130) | 0.214 (0.184–0.283) | +0.185 (0.135–0.233) |
| Any injury | 0.777 (0.758–0.796) | 0.711 (0.692–0.731) | 0.789 (0.770–0.806) | 0.574 (0.544–0.615) | 0.464 (0.436–0.502) | 0.591 (0.562–0.631) | +0.066 (0.044–0.088) |
| Active extravasation | 0.671 (0.632–0.710) | 0.589 (0.550–0.629) | 0.673 (0.633–0.711) | 0.150 (0.124–0.200) | 0.089 (0.077–0.119) | 0.140 (0.118–0.189) | +0.082 (0.033–0.130) |

The clearest story is high-grade solid-organ injury, where Merlin reached **0.853 AUROC** with AP **0.403** at 8.4% prevalence, versus 0.638 AUROC / 0.132 AP for CT-FM. Bowel injury, the rarest target (64 positives, 2.0%), reached 0.822 AUROC (AP 0.143). Fusion was not reliably better than Merlin alone: paired Merlin − fusion ΔAUROC CIs included zero for six of seven targets (high-grade +0.004, 95% CI −0.004–0.012; bowel +0.014, −0.010–0.038; liver +0.001, −0.007–0.009; kidney −0.004, −0.016–0.008; spleen −0.007, −0.016–0.002; extravasation −0.002, −0.020–0.017), and fusion was significantly better only for any injury (Merlin − fusion −0.011, 95% CI −0.019 to −0.004).

**Table 3. Calibration of out-of-fold probe probabilities (Brier score and 10-bin ECE, pooled).**

| Target | Merlin Brier | Merlin ECE | CT-FM Brier | CT-FM ECE | Fusion Brier | Fusion ECE |
|---|---:|---:|---:|---:|---:|---:|
| High-grade solid-organ | 0.063 | 0.014 | 0.085 | 0.051 | 0.063 | 0.018 |
| Bowel | 0.020 | 0.007 | 0.032 | 0.028 | 0.020 | 0.007 |
| Spleen | 0.083 | 0.020 | 0.102 | 0.064 | 0.082 | 0.019 |
| Liver | 0.076 | 0.019 | 0.089 | 0.026 | 0.077 | 0.023 |
| Kidney | 0.051 | 0.012 | 0.082 | 0.068 | 0.052 | 0.015 |
| Any injury | 0.158 | 0.025 | 0.182 | 0.048 | 0.155 | 0.025 |
| Active extravasation | 0.060 | 0.022 | 0.085 | 0.077 | 0.060 | 0.026 |

Merlin and fusion calibration errors were low (Merlin ECE 0.007–0.025); CT-FM was less well calibrated (ECE 0.026–0.077).

**Table 4. Paired AUROC differences across feature sets (95% bootstrap CIs, 2,000 replicates).**

| Target | Merlin − CT-FM | Merlin − Fusion | CT-FM − Fusion |
|---|---|---|---|
| High-grade solid-organ | +0.214 (0.181 to 0.247) | +0.004 (−0.004 to 0.012) | −0.211 (−0.241 to −0.179) |
| Bowel | +0.146 (0.074 to 0.222) | +0.014 (−0.010 to 0.038) | −0.132 (−0.199 to −0.067) |
| Spleen | +0.118 (0.085 to 0.148) | −0.007 (−0.016 to 0.002) | −0.125 (−0.152 to −0.096) |
| Liver | +0.092 (0.062 to 0.124) | +0.001 (−0.007 to 0.009) | −0.091 (−0.120 to −0.064) |
| Kidney | +0.185 (0.135 to 0.233) | −0.004 (−0.016 to 0.008) | −0.189 (−0.233 to −0.143) |
| Any injury | +0.066 (0.044 to 0.088) | −0.011 (−0.019 to −0.004) | −0.078 (−0.096 to −0.058) |
| Active extravasation | +0.082 (0.033 to 0.130) | −0.002 (−0.020 to 0.017) | −0.084 (−0.125 to −0.042) |

### 3.2 Zero-shot performance is weak and highly sensitive to prompt wording

Table 5 summarises the zero-shot ensemble and prompt sensitivity. Ensemble AUROC ranged from **0.5965** (active extravasation) to **0.7002** (spleen); ensemble AP was 0.0388 (bowel) to 0.3652 (any injury). All point estimates and CIs are in the table.

**Table 5. Merlin zero-shot ensemble performance and prompt-pair sensitivity across ten frozen phrasings.**

| Target | Pos / n | Ensemble AUROC (95% CI) | Ensemble AP (95% CI) | Prompt AUROC mean ± SD | Min–max | Range | Mean pairwise Spearman | Margin sign change |
|---|---|---|---|---|---|---|---|---|
| Bowel | 64/3,147 | 0.621 (0.560–0.682) | 0.039 (0.023–0.082) | 0.605 ± 0.128 | 0.448–0.727 | 0.279 | 0.403 | 87.2% |
| Spleen | 354/3,147 | 0.700 (0.673–0.728) | 0.223 (0.193–0.264) | 0.644 ± 0.097 | 0.519–0.730 | 0.211 | 0.454 | 65.8% |
| Liver | 321/3,147 | 0.664 (0.634–0.693) | 0.167 (0.144–0.196) | 0.625 ± 0.047 | 0.560–0.685 | 0.125 | 0.452 | 81.0% |
| Kidney | 182/3,147 | 0.644 (0.606–0.683) | 0.099 (0.078–0.129) | 0.611 ± 0.067 | 0.525–0.694 | 0.169 | 0.404 | 76.1% |
| Any injury | 855/3,147 | 0.620 (0.598–0.640) | 0.365 (0.338–0.396) | 0.604 ± 0.071 | 0.493–0.685 | 0.191 | 0.458 | 90.4% |
| Active extravasation | 200/3,147 | 0.596 (0.555–0.637) | 0.094 (0.076–0.120) | 0.582 ± 0.058 | 0.506–0.633 | 0.127 | 0.505 | 84.4% |

The widest wording swing was **bowel injury**: the same model and scans produced per-prompt AUROCs from **0.448** to **0.727** (range 0.279, SD 0.128; 87.2% of patients changed margin sign across phrasings). The narrowest was liver (SD 0.047, range 0.125). Even for spleen, where ensemble AUROC reached 0.700, prompt-level AUROC ranged 0.519–0.730. Tables 6 and 7 report every per-prompt AUROC and AP value; pairwise Spearman correlations averaged 0.403–0.505 across targets (the 90 off-diagonal prompt pairs per target), confirming that phrasings rank patients only moderately consistently.

**Table 6. Per-prompt AUROC for the ten frozen positive/negative pairs (P1–P10 in frozen bank order).**

| Target | P1 | P2 | P3 | P4 | P5 | P6 | P7 | P8 | P9 | P10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Bowel | 0.460 | 0.713 | 0.652 | 0.727 | 0.448 | 0.686 | 0.477 | 0.727 | 0.708 | 0.449 |
| Spleen | 0.528 | 0.723 | 0.674 | 0.730 | 0.519 | 0.724 | 0.559 | 0.728 | 0.723 | 0.527 |
| Liver | 0.560 | 0.685 | 0.604 | 0.679 | 0.563 | 0.664 | 0.580 | 0.640 | 0.656 | 0.622 |
| Kidney | 0.541 | 0.689 | 0.595 | 0.694 | 0.525 | 0.650 | 0.548 | 0.665 | 0.656 | 0.546 |
| Any injury | 0.501 | 0.685 | 0.636 | 0.673 | 0.493 | 0.643 | 0.579 | 0.645 | 0.650 | 0.537 |
| Active extravasation | 0.518 | 0.621 | 0.620 | 0.629 | 0.519 | 0.626 | 0.506 | 0.630 | 0.633 | 0.518 |

**Table 7. Per-prompt AP for the ten frozen positive/negative pairs (P1–P10).**

| Target | P1 | P2 | P3 | P4 | P5 | P6 | P7 | P8 | P9 | P10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Bowel | 0.023 | 0.044 | 0.030 | 0.048 | 0.022 | 0.034 | 0.021 | 0.048 | 0.039 | 0.020 |
| Spleen | 0.124 | 0.241 | 0.203 | 0.249 | 0.118 | 0.245 | 0.133 | 0.250 | 0.249 | 0.120 |
| Liver | 0.113 | 0.186 | 0.144 | 0.191 | 0.121 | 0.172 | 0.133 | 0.158 | 0.166 | 0.146 |
| Kidney | 0.068 | 0.132 | 0.093 | 0.133 | 0.064 | 0.110 | 0.076 | 0.110 | 0.124 | 0.067 |
| Any injury | 0.275 | 0.453 | 0.394 | 0.433 | 0.269 | 0.405 | 0.338 | 0.392 | 0.410 | 0.296 |
| Active extravasation | 0.066 | 0.116 | 0.106 | 0.111 | 0.073 | 0.113 | 0.072 | 0.113 | 0.108 | 0.073 |

### 3.3 Few-shot labeling efficiency: most targets need the full training set

Table 8 reports AUROC (mean ± SD across 15 seeded draws per fold, 75 fold-draws per N) for all five key targets and kidney, plus the exact sample-size milestones. Table 9 gives full-data AP and the one-class draw fraction at N = 20.

**Table 8. Few-shot AUROC (mean ± SD across draws) by prefix size, with sample-size milestones.**

| Target | Method | N=20 | N=50 | N=100 | N=200 | Full (~2,518) | First N beating zero-shot | ≥95% peak N | AP within 0.02 of full N |
|---|---|---|---|---|---|---|---|---|---|
| Bowel | Merlin | 0.539 ± 0.093 | 0.571 ± 0.110 | 0.607 ± 0.107 | 0.637 ± 0.096 | 0.803 ± 0.033 | N=200 | full | full |
| Bowel | CT-FM | 0.504 ± 0.054 | 0.516 ± 0.059 | 0.534 ± 0.079 | 0.550 ± 0.074 | 0.700 ± 0.044 | full | full | full |
| Bowel | Fusion | 0.536 ± 0.091 | 0.569 ± 0.108 | 0.604 ± 0.107 | 0.637 ± 0.095 | 0.772 ± 0.049 | N=200 | full | full |
| Liver | Merlin | 0.617 ± 0.084 | 0.647 ± 0.072 | 0.676 ± 0.052 | 0.696 ± 0.048 | 0.774 ± 0.021 | N=100 | full | full |
| Liver | CT-FM | 0.516 ± 0.044 | 0.535 ± 0.044 | 0.552 ± 0.039 | 0.569 ± 0.045 | 0.707 ± 0.040 | full | full | full |
| Liver | Fusion | 0.610 ± 0.081 | 0.642 ± 0.073 | 0.671 ± 0.054 | 0.691 ± 0.048 | 0.770 ± 0.031 | N=100 | full | full |
| Spleen | Merlin | 0.599 ± 0.088 | 0.643 ± 0.070 | 0.672 ± 0.049 | 0.696 ± 0.039 | 0.759 ± 0.016 | full | full | full |
| Spleen | CT-FM | 0.512 ± 0.038 | 0.516 ± 0.038 | 0.533 ± 0.036 | 0.560 ± 0.039 | 0.689 ± 0.023 | not by full | full | full |
| Spleen | Fusion | 0.594 ± 0.082 | 0.640 ± 0.068 | 0.671 ± 0.051 | 0.699 ± 0.038 | 0.760 ± 0.015 | full | full | full |
| Any injury | Merlin | 0.624 ± 0.058 | 0.642 ± 0.045 | 0.666 ± 0.037 | 0.688 ± 0.031 | 0.713 ± 0.014 | N=20 | N=200 | N=200 |
| Any injury | CT-FM | 0.522 ± 0.032 | 0.538 ± 0.026 | 0.552 ± 0.029 | 0.582 ± 0.024 | 0.712 ± 0.021 | full | full | full |
| Any injury | Fusion | 0.622 ± 0.057 | 0.646 ± 0.045 | 0.669 ± 0.038 | 0.694 ± 0.029 | 0.729 ± 0.023 | N=20 | N=200 | full |
| Active extravasation | Merlin | 0.520 ± 0.065 | 0.535 ± 0.071 | 0.541 ± 0.058 | 0.572 ± 0.052 | 0.607 ± 0.029 | full | full | full |
| Active extravasation | CT-FM | 0.513 ± 0.044 | 0.528 ± 0.047 | 0.535 ± 0.051 | 0.540 ± 0.043 | 0.622 ± 0.028 | full | full | full |
| Active extravasation | Fusion | 0.522 ± 0.062 | 0.540 ± 0.068 | 0.548 ± 0.055 | 0.578 ± 0.046 | 0.633 ± 0.025 | full | full | full |
| Kidney | Merlin | 0.562 ± 0.081 | 0.596 ± 0.087 | 0.634 ± 0.070 | 0.667 ± 0.060 | 0.730 ± 0.060 | N=200 | full | full |
| Kidney | CT-FM | 0.499 ± 0.039 | 0.506 ± 0.044 | 0.517 ± 0.047 | 0.522 ± 0.046 | 0.617 ± 0.041 | not by full | full | full |
| Kidney | Fusion | 0.556 ± 0.077 | 0.591 ± 0.084 | 0.628 ± 0.068 | 0.657 ± 0.060 | 0.741 ± 0.035 | N=200 | full | full |

**Table 9. Full-data few-shot AP and one-class draw frequency.**

| Target | Method | Full AP ± SD | Full AUROC ± SD | One-class draw fraction at N=20 |
|---|---|---|---|---|
| Bowel | Merlin | 0.125 ± 0.045 | 0.803 ± 0.033 | 65.3% |
| Bowel | CT-FM | 0.093 ± 0.057 | 0.700 ± 0.044 | 65.3% |
| Bowel | Fusion | 0.126 ± 0.065 | 0.772 ± 0.049 | 65.3% |
| Liver | Merlin | 0.353 ± 0.027 | 0.774 ± 0.021 | 10.7% |
| Liver | CT-FM | 0.215 ± 0.024 | 0.707 ± 0.040 | 10.7% |
| Liver | Fusion | 0.333 ± 0.039 | 0.770 ± 0.031 | 10.7% |
| Spleen | Merlin | 0.316 ± 0.027 | 0.759 ± 0.016 | 8.0% |
| Spleen | CT-FM | 0.238 ± 0.026 | 0.689 ± 0.023 | 8.0% |
| Spleen | Fusion | 0.340 ± 0.024 | 0.760 ± 0.015 | 8.0% |
| Any injury | Merlin | 0.482 ± 0.014 | 0.713 ± 0.014 | 0.0% |
| Any injury | CT-FM | 0.465 ± 0.030 | 0.712 ± 0.021 | 0.0% |
| Any injury | Fusion | 0.513 ± 0.032 | 0.729 ± 0.023 | 0.0% |
| Active extravasation | Merlin | 0.133 ± 0.031 | 0.607 ± 0.029 | 24.0% |
| Active extravasation | CT-FM | 0.115 ± 0.011 | 0.622 ± 0.028 | 24.0% |
| Active extravasation | Fusion | 0.131 ± 0.027 | 0.633 ± 0.025 | 24.0% |
| Kidney | Merlin | 0.172 ± 0.026 | 0.730 ± 0.060 | 36.0% |
| Kidney | CT-FM | 0.107 ± 0.038 | 0.617 ± 0.041 | 36.0% |
| Kidney | Fusion | 0.175 ± 0.011 | 0.741 ± 0.035 | 36.0% |

With frozen C = 1, few-shot performance improved slowly until the full prefix. For Merlin, the first prefix beating the fold-weighted zero-shot AUROC was **N = 200 for bowel (0.637 vs zero-shot 0.624)**, **N = 100 for liver (0.676 vs 0.664)**, **N = 200 for kidney (0.667 vs 0.644)**, and **N = 20 for any injury (0.624 vs 0.620)**; spleen (zero-shot 0.701) and active extravasation (0.595) only crossed zero-shot at the full prefix (~2,518; 0.759 and 0.607). Only **any injury** reached within 0.02 AP of full and ≥95% of full AUROC at N = 200; the other four key targets required the full dataset. CT-FM never beat zero-shot below the full prefix and remained below zero-shot at full for spleen (0.689 vs 0.701) and kidney (0.617 vs 0.644). Because these curves used fixed C = 1 and 15 draws, their full-data endpoints are lower than the inner-CV-tuned probes in Table 2 (e.g., bowel 0.803 vs 0.822; spleen 0.759 vs 0.808).

### 3.4 Retrospective queue simulation: median benefit, tail exposure

Table 10 reports the base scenario (6 scans/hour, 8-minute read, 1-minute score latency, 2,500 streams). Table 11 reports stress scenarios.

**Table 10. Base retrospective queue simulation (wait in minutes; base point estimate with 200-replicate bootstrap 95% CI; 2,500 streams).**

| Patient group | Policy | Median wait [95% CI] | p90 wait [95% CI] | Mean wait | Waiting >30 min | Waiting >60 min |
|---|---|---|---:|---:|---:|
| Active extravasation positive | FIFO | 10.43 [9.17–10.50] | 39.94 [35.70–40.17] | 16.01 | 17.2% | 3.4% |
| Active extravasation positive | Merlin extravasation probe | 5.37 [4.89–5.50] | 38.54 [29.77–41.56] | 12.38 | 12.0% | 7.2% |
| Active extravasation positive | Fusion extravasation probe | 5.37 [4.91–5.52] | 38.05 [29.98–40.67] | 12.29 | 11.8% | 7.1% |
| Active extravasation positive | High-grade solid-organ fusion probe | 5.65 [5.10–5.75] | 44.41 [34.54–46.94] | 13.55 | 14.0% | 8.5% |
| Active extravasation positive | Merlin zero-shot extravasation | 5.75 [5.22–5.92] | 47.13 [37.62–49.37] | 14.05 | 14.9% | 9.2% |
| High-grade solid-organ positive | FIFO | 10.37 [9.20–10.35] | 40.26 [36.32–39.52] | 16.02 | 17.3% | 3.4% |
| High-grade solid-organ positive | Merlin extravasation probe | 5.36 [4.95–5.51] | 38.11 [30.22–39.80] | 12.26 | 11.8% | 7.0% |
| High-grade solid-organ positive | Fusion extravasation probe | 5.42 [5.01–5.54] | 39.15 [31.24–40.92] | 12.46 | 12.1% | 7.2% |
| High-grade solid-organ positive | High-grade solid-organ fusion probe | 4.71 [4.36–4.82] | 21.86 [16.99–22.73] | 9.07 | 6.7% | 3.8% |
| High-grade solid-organ positive | Merlin zero-shot extravasation | 5.29 [4.89–5.41] | 34.54 [27.47–35.89] | 11.66 | 10.7% | 6.2% |
| All patients | FIFO | 10.37 [9.70–9.70] | 40.55 [38.17–38.17] | 16.02 | 17.2% | 3.4% |
| All patients | Merlin extravasation probe | 6.30 [6.04–6.12] | 57.36 [54.20–54.98] | 16.01 | 18.2% | 11.3% |
| All patients | Fusion extravasation probe | 6.30 [6.04–6.11] | 57.40 [54.25–55.06] | 16.01 | 18.2% | 11.3% |
| All patients | High-grade solid-organ fusion probe | 6.30 [6.04–6.11] | 57.39 [54.21–54.98] | 16.01 | 18.2% | 11.3% |
| All patients | Merlin zero-shot extravasation | 6.30 [6.03–6.12] | 57.40 [54.10–54.98] | 16.01 | 18.2% | 11.3% |

In the base scenario, Merlin prioritization cut the median wait for active-extravasation-positive patients by **5.06 minutes** (10.43 → 5.37; paired mean Δ −5.05, MC SE 0.04) and for high-grade solid-organ-positive patients by **5.01 minutes** (10.37 → 5.36). The p90 wait changed little for the Merlin extravasation policy (39.94 → 38.54, Δ −1.40 min; high-grade 40.26 → 38.11, Δ −2.15 min), and the proportion waiting >60 minutes rose (3.4% → 7.2% for extravasation-positive patients). The dedicated high-grade solid-organ fusion probe produced the largest high-grade benefit: median 4.71, p90 **21.86** minutes, and >30-minute waiting fell from 17.3% to 6.7%. For all patients, prioritization lowered the median (10.37 → 6.30) but increased p90 from 40.55 to 57.36 minutes and >60-minute waiting from 3.4% to 11.3% — a clear tail-harm signal.

**Table 11. Stress scenarios (wait in minutes; point estimates with between-stream MC SE, 1,000 streams each).**

| Scenario | Group | Policy | Median wait | p90 wait | MC SE (median / p90) |
|---|---|---|---:|---:|---|
| 4 scans/hr, 12-min read | Extravasation positive | FIFO | 15.53 | 59.89 | 0.11 / 0.48 |
| 4 scans/hr, 12-min read | Extravasation positive | Merlin extravasation probe | 8.37 | 63.76 | 0.05 / 0.52 |
| 4 scans/hr, 12-min read | Extravasation positive | High-grade organ fusion probe | 8.82 | 67.08 | 0.06 / 0.45 |
| 4 scans/hr, 12-min read | High-grade solid-organ positive | FIFO | 15.59 | 60.07 | 0.11 / 0.44 |
| 4 scans/hr, 12-min read | High-grade solid-organ positive | Merlin extravasation probe | 8.40 | 63.96 | 0.04 / 0.47 |
| 4 scans/hr, 12-min read | High-grade solid-organ positive | High-grade organ fusion probe | 7.28 | 49.66 | 0.03 / 0.66 |
| 7 scans/hr, 8-min read | Extravasation positive | FIFO | 42.10 | 122.79 | 0.71 / 1.68 |
| 7 scans/hr, 8-min read | Extravasation positive | Merlin extravasation probe | 31.03 | 123.57 | 0.91 / 1.65 |
| 7 scans/hr, 8-min read | Extravasation positive | High-grade organ fusion probe | 34.88 | 123.72 | 0.91 / 1.65 |
| 7 scans/hr, 8-min read | High-grade solid-organ positive | FIFO | 41.86 | 122.82 | 0.68 / 1.64 |
| 7 scans/hr, 8-min read | High-grade solid-organ positive | Merlin extravasation probe | 31.11 | 123.42 | 0.89 / 1.62 |
| 7 scans/hr, 8-min read | High-grade solid-organ positive | High-grade organ fusion probe | 22.36 | 122.42 | 0.85 / 1.65 |
| 4.5 scans/hr, 8-min read | Extravasation positive | FIFO | 2.87 | 16.56 | 0.04 / 0.09 |
| 4.5 scans/hr, 8-min read | Extravasation positive | Merlin extravasation probe | 2.10 | 11.07 | 0.03 / 0.09 |
| 4.5 scans/hr, 8-min read | Extravasation positive | High-grade organ fusion probe | 2.14 | 12.28 | 0.03 / 0.10 |
| 4.5 scans/hr, 8-min read | High-grade solid-organ positive | FIFO | 2.93 | 16.78 | 0.04 / 0.08 |
| 4.5 scans/hr, 8-min read | High-grade solid-organ positive | Merlin extravasation probe | 2.13 | 11.11 | 0.02 / 0.08 |
| 4.5 scans/hr, 8-min read | High-grade solid-organ positive | High-grade organ fusion probe | 2.01 | 8.23 | 0.02 / 0.03 |
| Base rate, 0-min score latency | Extravasation positive | FIFO | 10.35 | 39.93 | 0.08 / 0.32 |
| Base rate, 0-min score latency | Extravasation positive | Merlin extravasation probe | 4.77 | 39.47 | 0.03 / 0.54 |
| Base rate, 0-min score latency | Extravasation positive | High-grade organ fusion probe | 5.06 | 45.09 | 0.03 / 0.52 |
| Base rate, 5-min score latency | Extravasation positive | FIFO | 10.35 | 39.93 | 0.08 / 0.32 |
| Base rate, 5-min score latency | Extravasation positive | Merlin extravasation probe | 7.54 | 36.34 | 0.03 / 0.52 |
| Base rate, 5-min score latency | Extravasation positive | High-grade organ fusion probe | 7.67 | 41.18 | 0.03 / 0.52 |
| Base rate, 5-min score latency | High-grade solid-organ positive | FIFO | 10.39 | 40.05 | 0.07 / 0.29 |
| Base rate, 5-min score latency | High-grade solid-organ positive | Merlin extravasation probe | 7.55 | 35.69 | 0.03 / 0.48 |
| Base rate, 5-min score latency | High-grade solid-organ positive | High-grade organ fusion probe | 7.20 | 22.89 | 0.02 / 0.38 |

At 4 scans/hour with 12-minute reads (80% utilization), Merlin prioritization cut the extravasation-positive median from 15.53 to 8.37 minutes (Δ −7.2), but p90 rose from 59.89 to 63.76 minutes (Δ +3.9); the dedicated high-grade probe cut high-grade p90 from 60.07 to 49.66 minutes. At 7 scans/hour (overloaded), median waits fell (42.10 → 31.03 extravasation-positive) while p90 stayed near 123 minutes for every policy; the dedicated high-grade probe lowered the high-grade median to 22.36 but not its p90 (122.42). At 5-minute score latency, median benefit shrank (10.35 → 7.54) and p90 was essentially unchanged. At 0-minute latency, median fell to 4.77 and p90 to 39.47. At 4.5 scans/hour, median fell from 2.87 to 2.10 and p90 from 16.56 to 11.07.

### 3.5 Runtime and compute cost

Evaluation wall time for the full cohort was **986.76 seconds** (~16.4 minutes). Reported compute cost for the full-cohort run (retrieval, extraction and evaluation) was approximately **$8.62 on one A100-80GB GPU**. The matched 3-way 500-patient evaluation wall time was **455.1 seconds**. No human adjudication costs were incurred because no clinician panel was run; that is a limitation, not a saving to celebrate.

### 3.6 Matched three-way 500-patient showdown: organ-level complementarity

After pinning `transformers==4.55.2`, Pillar0 loaded cleanly (0 missing keys, 93.1M parameters, 1,152-D) and was evaluated with Merlin and CT-FM on the same deterministic stratified 500-patient / 749-series subset (100 patients per fold; Table 1b), including a 3,712-D three-way fusion. Figure 4 summarizes the AUROC and paired contrasts; Tables 12–14 give the verified probe AUROC, AP and paired-difference results with 95% patient-bootstrap CIs (2,000 replicates, seed 2026). These absolute values are not comparable to the 3,147-patient benchmark because the matched subset has fewer training patients per fold (~400 vs ~2,518) and a different case mix; all contrasts below are within the matched subset.

**Table 12. Matched 3-way 500-patient showdown: frozen linear-probe AUROC (95% CI).**

| Target | Merlin 2,048-D AUROC (95% CI) | CT-FM 512-D AUROC (95% CI) | Pillar0 1,152-D AUROC (95% CI) | 3-way fusion 3,712-D AUROC (95% CI) |
|---|---|---|---|---|
| High-grade solid-organ (46 pos) | 0.768 (0.704–0.837) | 0.486 (0.389–0.585) | **0.887 (0.850–0.923)** | 0.843 (0.789–0.898) |
| Bowel (10 pos) | **0.830 (0.726–0.923)** | 0.314 (0.150–0.466) | 0.593 (0.438–0.759) | 0.713 (0.517–0.907) |
| Spleen (46 pos) | 0.804 (0.750–0.857) | 0.512 (0.414–0.610) | 0.808 (0.743–0.867) | **0.816 (0.766–0.867)** |
| Liver (54 pos) | 0.771 (0.694–0.845) | 0.671 (0.586–0.753) | 0.763 (0.692–0.829) | **0.778 (0.693–0.859)** |
| Kidney (28 pos) | 0.636 (0.497–0.766) | 0.621 (0.521–0.718) | **0.691 (0.561–0.813)** | 0.675 (0.539–0.806) |
| Any injury (137 pos) | 0.753 (0.706–0.799) | 0.594 (0.539–0.651) | **0.783 (0.737–0.828)** | 0.763 (0.714–0.811) |
| Active extravasation (33 pos) | 0.607 (0.499–0.713) | 0.488 (0.391–0.587) | **0.688 (0.600–0.770)** | 0.626 (0.521–0.731) |

Bold marks the point-best model per target; it does not imply a statistically significant paired difference (Table 14).

**Table 13. Matched 3-way 500-patient showdown: frozen linear-probe AP (95% CI).**

| Target | Merlin AP (95% CI) | CT-FM AP (95% CI) | Pillar0 AP (95% CI) | 3-way fusion AP (95% CI) |
|---|---|---|---|---|
| High-grade solid-organ | 0.283 (0.224–0.431) | 0.131 (0.095–0.242) | **0.439 (0.360–0.608)** | 0.394 (0.316–0.548) |
| Bowel | **0.231 (0.093–0.474)** | 0.034 (0.018–0.105) | 0.090 (0.039–0.269) | 0.212 (0.072–0.470) |
| Spleen | 0.285 (0.232–0.450) | 0.138 (0.105–0.236) | **0.402 (0.318–0.539)** | 0.314 (0.257–0.484) |
| Liver | 0.390 (0.306–0.538) | 0.247 (0.192–0.375) | 0.384 (0.293–0.527) | **0.445 (0.350–0.613)** |
| Kidney | 0.203 (0.136–0.356) | 0.141 (0.079–0.276) | 0.213 (0.130–0.370) | **0.241 (0.149–0.406)** |
| Any injury | 0.550 (0.487–0.646) | 0.353 (0.308–0.442) | **0.589 (0.525–0.682)** | 0.567 (0.500–0.660) |
| Active extravasation | 0.149 (0.105–0.287) | 0.090 (0.069–0.163) | **0.159 (0.105–0.283)** | 0.125 (0.095–0.234) |

**Table 14. Paired AUROC differences within the matched 500-patient 3-way cohort (95% bootstrap CI; P(Δ > 0)).**

| Target | Merlin − CT-FM | Merlin − Pillar0 | Merlin − Fusion | CT-FM − Pillar0 | CT-FM − Fusion | Pillar0 − Fusion |
|---|---|---|---|---|---|---|
| High-grade solid-organ | +0.282 (0.177 to 0.391) · 1.000 | −0.118 (−0.187 to −0.047) · 0.002 | −0.075 (−0.118 to −0.032) · 0.001 | −0.401 (−0.498 to −0.306) · 0.000 | −0.357 (−0.455 to −0.262) · 0.000 | +0.044 (−0.005 to 0.095) · 0.963 |
| Bowel | +0.515 (0.405 to 0.637) · 1.000 | +0.237 (0.145 to 0.320) · 1.000 | +0.116 (−0.006 to 0.241) · 0.965 | −0.279 (−0.439 to −0.130) · 0.000 | −0.399 (−0.532 to −0.273) · 0.000 | −0.120 (−0.241 to 0.004) · 0.033 |
| Spleen | +0.293 (0.186 to 0.402) · 1.000 | −0.004 (−0.072 to 0.067) · 0.450 | −0.012 (−0.053 to 0.032) · 0.278 | −0.297 (−0.417 to −0.178) · 0.000 | −0.305 (−0.403 to −0.210) · 0.000 | −0.008 (−0.064 to 0.043) · 0.394 |
| Liver | +0.100 (0.019 to 0.181) · 0.991 | +0.008 (−0.068 to 0.086) · 0.575 | −0.007 (−0.053 to 0.041) · 0.386 | −0.092 (−0.184 to 0.000) · 0.026 | −0.107 (−0.178 to −0.033) · 0.006 | −0.015 (−0.076 to 0.047) · 0.332 |
| Kidney | +0.015 (−0.163 to 0.185) · 0.576 | −0.055 (−0.152 to 0.029) · 0.117 | −0.039 (−0.109 to 0.025) · 0.118 | −0.070 (−0.225 to 0.084) · 0.187 | −0.054 (−0.212 to 0.108) · 0.255 | +0.016 (−0.039 to 0.075) · 0.721 |
| Any injury | +0.159 (0.095 to 0.223) · 1.000 | −0.030 (−0.081 to 0.020) · 0.120 | −0.009 (−0.041 to 0.024) · 0.305 | −0.189 (−0.254 to −0.123) · 0.000 | −0.169 (−0.225 to −0.110) · 0.000 | +0.021 (−0.014 to 0.055) · 0.870 |
| Active extravasation | +0.119 (−0.026 to 0.269) · 0.948 | −0.082 (−0.180 to 0.014) · 0.053 | −0.019 (−0.081 to 0.039) · 0.270 | −0.201 (−0.339 to −0.057) · 0.005 | −0.138 (−0.275 to −0.014) · 0.016 | +0.062 (−0.014 to 0.137) · 0.941 |

P(Δ > 0) is the fraction of defined bootstrap replicates with a positive delta; some bowel and kidney replicates were undefined because a resampled fold lacked a class (bowel: 1,015 defined / 985 undefined; kidney: 1,904 / 96; other targets ≥1,993 defined).

**Pillar0 leads high-grade solid-organ injury and active extravasation.** On high-grade solid-organ injury (46 positives), Pillar0 reached **0.8866 AUROC (95% CI 0.850–0.923)** and **0.4391 AP (0.360–0.608)**, compared with Merlin 0.7683 (0.704–0.837; AP 0.283), CT-FM 0.4861 (0.389–0.585) and 3-way fusion 0.8431 (0.789–0.898). The paired Pillar0 − Merlin difference was **+0.118 (95% CI 0.047–0.187; P(Pillar0 > Merlin) = 0.998)**, and Pillar0 also beat CT-FM (+0.401, 0.306–0.498) and fusion point estimates (+0.044, −0.005 to 0.095; P = 0.963). For active extravasation (33 positives), Pillar0 reached **0.6885 (0.600–0.770)** versus Merlin 0.6069 (0.499–0.713), CT-FM 0.4878 (0.391–0.587) and fusion 0.6261 (0.521–0.731). The Pillar0 − Merlin difference was **+0.082 (95% CI −0.014 to 0.180; P = 0.947)**, so its confidence interval included zero, whereas Pillar0 − CT-FM was +0.201 (0.057–0.339; P = 0.995).

**Merlin remains best for bowel injury.** Bowel is the rarest endpoint (10 positives in the 500-patient subset), and the models diverged sharply: Merlin reached **0.8296 AUROC (0.726–0.923; AP 0.231)** versus Pillar0 0.5929 (0.438–0.759; AP 0.090), CT-FM 0.3143 (0.150–0.466) and 3-way fusion 0.7133 (0.517–0.907). The paired Merlin − Pillar0 difference was **+0.237 (95% CI 0.145–0.320; P = 1.000)** and Merlin − CT-FM was +0.515 (0.405–0.637). Merlin − fusion was +0.116 (−0.006 to 0.241; P = 0.965), so the fusion point estimate was lower but its CI narrowly included zero. These wide bowel intervals reflect the small number of positives and the 985/2,000 undefined bootstrap replicates.

**Three-way fusion is point-best only on liver and spleen, without significant paired gains.** Fusion reached **0.7780 AUROC (0.693–0.859; AP 0.445)** for liver and **0.8164 (0.766–0.867; AP 0.314)** for spleen, ahead of every single model as a point estimate. However, all paired fusion-versus-best-single intervals included zero: for liver, fusion − Merlin +0.007 (−0.041 to 0.053) and fusion − Pillar0 +0.015 (−0.047 to 0.076); for spleen, fusion − Merlin +0.012 (−0.032 to 0.053) and fusion − Pillar0 +0.008 (−0.043 to 0.064). For kidney and any injury, Pillar0 was point-best (0.691 and 0.783, respectively) but paired intervals again included zero (Pillar0 − Merlin +0.055, −0.029 to 0.152; +0.030, −0.020 to 0.081). CT-FM was the weakest feature set on this subset, with point AUROC below chance for high-grade solid-organ (0.486), bowel (0.314), spleen (0.512) and active extravasation (0.488).

**Calibration and zero-shot on the matched subset.** Pooled Brier/ECE for Pillar0 were 0.0206/0.0171 (bowel), 0.0543/0.0390 (kidney), 0.0629/0.0407 (extravasation), 0.0710/0.0383 (high-grade), 0.0745/0.0373 (spleen), 0.0858/0.0316 (liver) and 0.1664/0.0711 (any injury); CT-FM was least well calibrated on high-grade (Brier 0.1533, ECE 0.1617) and any injury (0.2010/0.0537). Merlin zero-shot ensemble AUROC on the matched subset ranged **0.631 (bowel; 0.467–0.797)** to **0.743 (spleen; 0.672–0.813)**, with prompt-level SD 0.049–0.105 and sign-change fractions 68.6%–89.2%; extravasation zero-shot AUROC was 0.650 (0.547–0.751), above Merlin's probe (0.607) but below Pillar0's (0.688). Because this is a different, smaller cohort, these zero-shot values do not supersede the full-cohort prompt-sensitivity result in Section 3.2.

---

## 4. Discussion

### 4.1 Zero-shot prompting is not a substitute for a frozen linear probe

On this cohort, the two ways of using Merlin differed sharply. The zero-shot ensemble reached AUROC 0.596–0.700 across six targets, whereas a frozen linear probe on the same model's 2,048-D features reached 0.777–0.853 on the six non-extravasation endpoints (high-grade solid-organ 0.853). The gap is largest for bowel (+0.201 AUROC over zero-shot), kidney (+0.150), any injury (+0.157), liver (+0.137), spleen (+0.107) and extravasation (+0.075). The frozen head needs only ~2,500 labelled patients per fold and no encoder fine-tuning, which makes it the more defensible baseline for any future claim of zero-shot capability on abdominal trauma CT.

Zero-shot performance is also unstable in a way that a single aggregate score hides. Ten clinically equivalent prompt pairs produced prompt-level AUROCs spanning 0.448–0.727 for bowel and 0.506–0.633 for extravasation; SDs ranged 0.047 (liver) to 0.128 (bowel). Pairwise rank correlations among phrasings averaged 0.40–0.51, and 65.8%–90.4% of patients had a margin whose sign changed across phrasings. This means that for a large share of patients the zero-shot decision ("present" vs "absent") depends on which sensible sentence a developer happened to choose. The ensemble helps only modestly and does not remove the problem: it averages correlated margins (mean pairwise Spearman was positive) and cannot recover a prompt-free signal. Any future zero-shot report on this task should include the full prompt-sensitivity panel, not just a best prompt or a single average.

### 4.2 Model choice is endpoint-specific: CT-FM lags, while Pillar0 and Merlin split the organ-level tasks

On the full cohort, Merlin's frozen probe beat CT-FM's probe by +0.066 to +0.214 AUROC across all seven endpoints, and every paired 95% CI excluded zero. The advantage was largest for high-grade solid-organ injury (+0.214; 0.853 vs 0.638) and kidney (+0.185; 0.794 vs 0.609), and smallest for any injury (+0.066; 0.777 vs 0.711) where CT-FM still reached 0.711. CT-FM's 512-D self-supervised features were not competitive on the organ-level and grade-level endpoints in this full-cohort linear-probe setting. The modest dimensional difference (2,048 vs 512) may contribute, but the gradient is large enough that label adequacy or self-supervised objective likely matter more than width alone; this benchmark cannot separate those explanations.

The matched 500-patient three-way showdown qualifies that picture: CT-FM remained the weakest feature set (AUROC 0.314–0.671), but Pillar0—a domain-specific 3D abdominal CT encoder with a multi-window RAVE/RATE adapter—outperformed Merlin on high-grade solid-organ injury (0.887 vs 0.768; +0.118, 95% CI 0.047–0.187) and was point-best on active extravasation (0.688 vs 0.607; +0.082, 95% CI −0.014 to 0.180). Merlin, however, retained a large advantage on bowel injury (0.830 vs Pillar0 0.593; +0.237, 0.145–0.320). This is organ-level complementarity rather than a single best model. A plausible, untested explanation is that Pillar0's abdominal CT windowing and contrast-sensitive preprocessing help on solid-organ grade and small hyperdense extravasation, while Merlin's text-image pretraining encodes bowel/visceral injury differently; the present benchmark cannot separate those mechanisms because it has one training cohort and no ablation of preprocessing or pretraining objective.

Fusion did not dominate in either setting. On the full cohort, 2,560-D Merlin + CT-FM fusion added value over Merlin alone only for any injury (+0.011 AUROC, 95% CI 0.004–0.019) and was statistically indistinguishable on the other six endpoints. On the matched 500-patient subset, 3,712-D three-way fusion was point-best for liver (0.778) and spleen (0.816) but every fusion-versus-best-single paired interval included zero. With ~2,500 training patients in the full cohort, concatenating weaker features mostly adds noise; in the smaller 500-patient subset, the three-way fusion may also pay a dimensionality penalty (3,712-D with ~80 training patients per fold). "More features from more models" is not automatically better.

### 4.3 Active extravasation remains the ceiling

Active extravasation was the hardest endpoint for every method on the full cohort: Merlin probe 0.671 (95% CI 0.632–0.710), fusion 0.673 (0.633–0.711), CT-FM 0.589 (0.550–0.629) and zero-shot ensemble 0.596 (0.555–0.637); AP was 0.150 for Merlin at 6.4% prevalence. On the matched 500-patient subset, Pillar0 raised the point estimate to **0.6885 (0.600–0.770)** versus Merlin 0.607 (0.499–0.713), but the paired Pillar0 − Merlin interval included zero (−0.014 to 0.180). Thus Pillar0 is a promising direction for extravasation, not a solution. Several non-exclusive explanations fit the remaining difficulty. First, the mirror has 2 × 2 × 3 mm voxels; extravasation appears as small hyperdense collections that can be lost or blurred by resampling. Second, at 200 full-cohort positives (33 in the matched subset) the label is rare and visually heterogeneous (arterial vs venous, small vs large, pseudoaneurysm vs active bleed), and the label audit notes low/high grade does not apply uniformly across organs. Third, the protocol explicitly required no arterial-phase or aortic-HU input; phase heterogeneity is therefore unmodelled. Fourth, a linear probe on pooled global features may not localize a small hyperdensity even when the encoder globally encodes it. The honest summary is that this benchmark does not solve extravasation; it sets a measured ceiling (0.671 on the full cohort) and shows that Pillar0 can move the point estimate upward on a matched subset without a conclusive paired gain. Higher-resolution DICOM-based evaluation with phase-aware models is needed before any stronger claim.

### 4.4 Label efficiency: full labels still matter

Few-shot curves are sobering for anyone hoping 100 labels suffice. With fixed C = 1, only any injury reached a stable plateau at N = 200 (within 0.02 AP and ≥95% of full AUROC); bowel reached the zero-shot threshold at N = 200 but needed the full ~2,518 labels to approach its full-data AUROC (0.803 vs 0.637 at N = 200) and AP (0.125). Liver crossed zero-shot at N = 100 (0.676 vs 0.664) but needed full data for AP catch-up; spleen and extravasation crossed zero-shot only at full data. For CT-FM, no below-full prefix beat zero-shot, and spleen/kidney remained below zero-shot even at full. This suggests that on this mirror, the realistic supervised budget is hundreds-to-thousands of patients, not tens; the zero-shot fallback is weak enough that "no labels" is not competitive for most targets.

Two caveats limit the few-shot conclusions. The stored run used 15 seeded draws per fold (not the prespecified 30) and fixed C = 1 rather than the inner-CV-tuned C used for primary probes; therefore full-data few-shot AUROC values are lower than Table 2 (e.g., bowel 0.803 vs 0.822, spleen 0.759 vs 0.808). One-class training draws were frequent at N = 20 for bowel (65.3%) and extravasation (24.0%) and were handled with constant probabilities as prespecified, which drags early-prefix means toward chance. The qualitative ordering (full data usually needed) is stable across this range, but exact catch-up Ns for methods with steep late slopes should be read as descriptive.

### 4.5 Queue prioritization: median gains with real tail costs

The queue simulation is explicitly synthetic: one reader, Poisson arrivals, fixed read times, no label information in scheduling. Under those assumptions, prioritizing by a trauma score roughly halved median wait for extravasation-positive and high-grade patients in the base scenario (10.4 → 5.4 min), and the dedicated high-grade organ probe also halved the high-grade p90 (40.3 → 21.9 min). But the tail is fragile: for the Merlin extravasation policy, extravasation-positive patients waiting >60 minutes rose from 3.4% to 7.2%; for all patients, p90 rose from 40.6 to 57.4 minutes. At higher load (4 scans/hour with 12-minute reads; 7 scans/hour), median gains persisted but p90 did not improve for the extravasation policy and worsened by ~3.9 minutes in the 4/hour 12-minute scenario. The dedicated high-grade probe was the only policy that improved p90 in every base-to-moderate stress scenario tested, and even it did not reduce the ~122-minute p90 at 7 scans/hour.

This pattern — median benefit plus tail harm — is exactly why the protocol required reporting harm to delayed positives and the p90 tail, and why the simulation must not be presented as evidence of clinical benefit. Operational adoption would need a risk-balanced scheduler, capacity headroom and prospective evaluation; the present numbers only show that the ordering policy can matter under idealized assumptions.

### 4.6 Pillar0 unlocked: pinning transformers==4.55.2 and the matched 3-way complementarity result

Pillar0 initially failed preflight under `transformers 5.27.1`: `AutoModel.from_pretrained` raised `AttributeError("'CLIPMultimodalAtlas' object has no attribute 'all_tied_weights_keys'")`, even though a Hugging Face token was present. This was an environment-version incompatibility, not evidence about the model. Pinning **`transformers==4.55.2`** resolved it: `YalaLab/Pillar0-AbdomenCT` loaded on one A100-80GB with **0 missing keys, 0 unexpected keys and 0 mismatched keys** (93.1M parameters, 1,152-D features; preflight recorded in `results/threeway_500/pillar0/preflight.json`). That unlocked the matched 500-patient / 749-series three-way showdown against Merlin and CT-FM under the same frozen-probe and bootstrap protocol.

The result is organ-level complementarity, not a uniform winner. Pillar0 led high-grade solid-organ injury (0.887 vs Merlin 0.768; +0.118, 95% CI 0.047–0.187) and active extravasation as a point estimate (0.688 vs 0.607; +0.082, 95% CI −0.014 to 0.180), was point-best for kidney (0.691) and any injury (0.783) without significant paired differences, and was well calibrated across most endpoints (ECE 0.017–0.041; any injury 0.071). Merlin remained clearly best for bowel injury (0.830 vs Pillar0 0.593; +0.237, 0.145–0.320), and 3,712-D fusion was point-best only for liver (0.778) and spleen (0.816), with no paired interval excluding zero. CT-FM was weakest on this subset (AUROC 0.314–0.671), consistent with the full-cohort gap.

Two boundaries of this result matter. First, Pillar0 was evaluated on the matched 500-patient subset, not the full 3,147 patients, so the original prespecified full-cohort Pillar0-minus-Merlin contrast remains uncomputed; absolute AUROCs differ across cohorts (e.g., Merlin high-grade 0.768 on the subset vs 0.853 on the full cohort). Second, the Pillar0 RAVE/RATE preprocessing adapter is reconstructed from the public RAVE + RATE source and is a documented adapter, not proven training equivalence. A full-cohort Pillar0 run with throughput optimization, preprocessing ablations and external validation is the logical next step.

---

## 5. Limitations

1. **Single training cohort, internal validation.** All results are five-fold internal validation on the RSNA 2023 training cohort. No hidden test set, external site, temporal validation or cross-scanner generalization was evaluated. The folds condition the CIs; they do not establish transportability.
2. **Resampled mirror, not native DICOM.** Volumes are 2 × 2 × 3 mm float32 NIfTI from the public mirror; no paired HU-fidelity comparison with original DICOM was performed in this run. Upsampling cannot restore lost detail, and small hyperdense extravasations may be under-represented. Results may not transfer to native-resolution images.
3. **Pillar0 is limited to the matched 500-patient subset, not the full 3,147-patient cohort.** The prespecified full-cohort Pillar0-minus-Merlin contrast remains uncomputed. Pillar0 loaded only after pinning `transformers==4.55.2` (0 missing keys, 93.1M parameters); its RAVE/RATE preprocessing adapter is reconstructed from public RAVE + RATE source and is not proven training-equivalent. The matched subset has 100 patients per fold (~400 training patients), 46 high-grade solid-organ positives and only 10 bowel positives, so its CIs are wider than the full-cohort CIs and absolute AUROCs should not be compared across the two cohorts. The 3,712-D three-way fusion was tested only on this subset.
4. **Prompt-bank scope.** Ten phrasings per target were tested for six targets; high-grade solid-organ injury was not prompted. Prompt sensitivity was measured with AUROC and AP, not calibration, and the ensemble can hide sign flips at the patient level. The matched 500-patient subset reused the same prompt bank but yields its own zero-shot estimates (ensemble AUROC 0.631–0.743), which are not directly comparable to the full-cohort values.
5. **Few-shot deviations.** 15 seeded draws per fold were stored (protocol: 30), and fixed C = 1 was used for the few-shot curves (primary probes used inner-CV-tuned C). The stored prefix grid was N = 20, 50, 100, 200 and full (~2,518 full cohort; ~400 in the 500-patient subset); N = 500 was not present in the stored JSON. One-class draws at low N pull means toward constant predictions; conditional-on-non-one-class results are more optimistic and are reported separately in the JSON, not here.
6. **Queue simulation deviations and scope.** Base simulation used 500 streams/fold (protocol: 1,000), and the base queue bootstrap used 200 replicates × 5 panel streams/fold (protocol: 2,000). Stress scenarios have Monte Carlo SEs only, not bootstrap CIs. In the stored JSON, FIFO all-patient bootstrap bounds collapse to a single value, and some base bootstrap bounds sit slightly above/below the base-run point estimates because the base point and bootstrap panel are different simulation estimates; both are shown as recorded. A secondary 500-patient queue simulation (300 streams/fold, 100-replicate bootstrap) is stored in the 3-way JSON but is not the primary three-way comparison. No observed wait times, reader behavior, outcomes or benefit are estimated.
7. **Label definitions.** Low or high solid-organ injury counts as positive for organ-level targets; bowel has only 64 positives (2.0%) in the full cohort and 10 (2.0%) in the matched 500-patient subset, making its CIs wide (full-cohort AUROC CI 0.773–0.867; matched-subset CI 0.726–0.923) and its full-cohort prompt SD largest (0.128). Negatives are target-negative, not healthy; co-injury is allowed.
8. **Compute cost provenance.** The ~$8.62 figure is from run accounting and is not stored inside the JSON; it excludes any external review or human time (none was incurred). The matched 3-way evaluation wall time (455.1 s) is stored in the 3-way JSON; extraction cost for the 500-patient Pillar0 run is not separately itemized.
9. **Matched three-way subset generalization.** The 500-patient subset is a deterministic stratified draw from the same training cohort, not an independent validation cohort. Selection stratified on any injury, extravasation and bowel and kept 100 patients per fold; it was not resampled across draws. The 3-way estimates therefore describe one internal subset and, like the full benchmark, carry no external-site or clinical-benefit claim.

---

## 6. Conclusion

On 3,147 patients and 4,711 3D CT series from the RSNA 2023 abdominal trauma training cohort, a frozen linear probe on Merlin's 2,048-D vision-language features reached 0.853 AUROC for high-grade solid-organ injury and 0.777–0.822 across the other solid-organ, bowel and any-injury endpoints, beating a self-supervised 3D CT model (CT-FM) by +0.07 to +0.21 AUROC on every endpoint without training any 3D layer. Zero-shot prompting on the same features reached only 0.596–0.700 AUROC, swung by SD 0.047–0.128 across ten clinically equivalent wordings, and flipped most patients' decision margins across phrasings. Pinning `transformers==4.55.2` unlocked Pillar0 and enabled a matched 500-patient three-way showdown: Pillar0 was point-best for high-grade solid-organ injury (0.887 vs Merlin 0.768) and active extravasation (0.688 vs 0.607, paired CI including zero), Merlin remained best for bowel (0.830 vs 0.593), and 3,712-D fusion was point-best only for liver (0.778) and spleen (0.816) with no significant paired gains. Active extravasation remains the hardest endpoint overall (full-cohort best 0.671 AUROC), and the retrospective queue simulation shows that histogram-style prioritization can halve median waits while leaving or worsening the p90 tail. These are internal, retrospective results on a resampled public mirror; they argue for frozen probing as a strong baseline, against treating zero-shot vision-language prompting as ready for trauma triage, and for matching the model to the organ-level task rather than assuming one foundation model wins everywhere.

---

## 7. Data, code and artifact availability

All figures, dashboard, tables and this manuscript were generated from verified files in the project repository:

- `results/full/p4_eval_full.json` — full-cohort evaluation (generated `2026-12-30T23:06:01Z`; n = 3,147; 4,711 series; 2,000-rep bootstrap; seed 2026).
- `results/threeway_500/p4_eval_3way_500.json` — matched 500-patient three-way showdown (generated `2026-12-31T11:17:12Z`; n = 500; 749 series; Pillar0 + Merlin + CT-FM + 3,712-D fusion; 2,000-rep bootstrap; seed 2026).
- `results/threeway_500/pillar0/preflight.json` — Pillar0 preflight under pinned `transformers==4.55.2` (0 missing keys; 93.1M params; 1,152-D).
- `results/pilot/pillar0/preflight.json` — historical Pillar0 preflight record under `transformers 5.27.1` (superseded by the 500-patient preflight above).
- `results/p4_feasibility.json` — dataset sizes, file inventory and preprocessing audit.
- `PROTOCOL_REVIEW.md` — prespecified protocol, source revisions and prompt bank rationale.
- `figures/fig1_zeroshot_vs_probes_3d_ct.png`, `figures/fig2_fewshot_efficiency_3d_ct.png`, `figures/fig3_simulated_worklist_triage.png`, `figures/fig4_threeway_pillar0_merlin_ctfm.png` — 300 DPI figures.
- `figures/p4_trauma_ct_dashboard.html` — standalone interactive dashboard (zero CDN, light/dark), including Section 5: 3-Way 500-Patient Showdown.
- `figures/carousel/slide_01.png`–`slide_06.png` — 1080 × 1350 carousel.

No patient-level data or embeddings are redistributed in this report; users must observe the original RSNA/Kaggle data-use terms.

---

## References

1. RSNA 2023 Abdominal Trauma Detection challenge (Kaggle). Training data and labels. https://www.kaggle.com/competitions/rsna-2023-abdominal-trauma-detection/data
2. RSNA Abdominal Traumatic Injury CT (RATIC) dataset description. *Radiology: Artificial Intelligence*. https://doi.org/10.1148/ryai.240101
3. Public NIfTI mirror `jherng/rsna-2023-abdominal-trauma-detection`, revision `48c87c494631745bd5735db31fe17aa3860a1aca`. https://huggingface.co/datasets/jherng/rsna-2023-abdominal-trauma-detection/tree/48c87c494631745bd5735db31fe17aa3860a1aca
4. Merlin vision-language model, revision `66dd0758`. https://huggingface.co/stanfordmimi/Merlin/tree/66dd07585de79e4d8d70d67806da88f3ccaa5a0c · https://doi.org/10.1038/s41586-026-10181-8
5. Pillar0-AbdomenCT, revision `d73d111b`. https://huggingface.co/YalaLab/Pillar0-AbdomenCT/tree/d73d111bb278b3f6411f3c8e72c7e6f8a5fb1bb8
6. CT-FM Feature Extractor (`project-lighter/CT-FM`), Apache-2.0. https://github.com/project-lighter/CT-FM · https://arxiv.org/abs/2501.09001
7. Project 4 protocol review and access audit (`PROTOCOL_REVIEW.md`, 30 December 2026).

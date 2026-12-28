# WearBP: Adaptive PPG Sampling for Cuffless Blood Pressure Tracking Under Power Constraints

**Lingjie Li** and **Weiyang Wang\***  
School of Statistics and Data Science, Zhejiang Gongshang University, Hangzhou 310018, China  
\*Corresponding author: `weiyang.wang@pop.zjgsu.edu.cn`

> **Release Status:** This manuscript is currently under review. Complete preprocessing, model training, strictly causal replay, and automated causality unit-test scripts will be publicly released in this repository upon publication.

---

## Overview

**WearBP** is a lightweight 29,437-parameter framework (27,523-parameter shared 16/64-Hz dual-rate estimator + 1,914-parameter causal controller; 12.0 KiB peak single-tensor activation footprint; 37.6 KiB mixed-precision Flash) for evaluating strictly causal adaptive photoplethysmography (PPG) sampling policies in cuffless blood pressure (BP) tracking under power constraints.

Key methodological elements evaluated in the paper:
- **Strictly Causal Two-Level Sensing Protocol:** Before each 8-s frame $t$, Level 1 selects hardware acquisition mode $s_t \in \{\text{Sleep LED (0 pts, max 1-frame wake)},\ \text{16 Hz (128 pts)},\ \text{64 Hz (520 pts)}\}$ strictly from observations $\le t-1$ (verified by automated causality unit tests: `0/35` future-mutation violations and `0/10` sleep-access violations across 4,186 continuous segments). Level 2 applies a 97.3k-MAC post-acquisition quality gate only on acquired frames where LED energy has already been paid.
- **Honest Mechanism Decomposition:** Across 622 held-out surgical patients (364,765 windows), lowering baseline sampling rate to causally anti-aliased 16 Hz with bounded sleep/gating drives primary analytical power reductions (`135.7 µW` vs. `208.3 µW` for Fixed 25 Hz; `+0.154 mmHg`, one-sided $p_{\mathrm{NI}} = 0.024$ at `0.25 mmHg` margin), whereas learned prospective 8-s-ahead 64-Hz burst scheduling shows no significant advantage over equal-budget random bursting on clean scalar BP (`p = 0.078`).
- **Semi-Synthetic Wrist-Artifact Stress & Coverage Reporting:** Evaluates 100%-timeline calibrated $\Delta\mathrm{BP3}$ error, update coverage, abrupt-change miss rate (`|ΔMAP| ≥ 10 mmHg`), and analytical MAX86141 + STM32U585 system power under 10%–30% injected real wrist-artifact blocks (3 random seeds).
- **Control-Aware Quantization Audit:** Demonstrates that All-INT8 post-training quantization flips `10.31%` of causal sampling decisions despite `< 0.09 mmHg` BP MAE shift, and protecting `1.0 KiB` of the controller decision head in INT16 reduces decision flips to `2.12%` (`0.37%` with `1.7 KiB` full-controller protection).

---

## Summary of Main Results (622 Held-Out Surgical Patients)

| Condition | Policy (Strictly Causal) | Est. Power (µW) | Update Cov. (%) | Cal. ΔBP3 MAE (mmHg) | Common Wave MAE (mmHg) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Clean OR (`N = 622`) | Constant-Anchor (40-s hold) | – | 100.0 | 15.176 | – |
| Clean OR (`N = 622`) | Fixed 25 Hz (Matched Ref.) | 208.3 | 100.0 | 9.289 | 11.164 (11.047\*) |
| Clean OR (`N = 622`) | Always-16 Hz (Ungated) | 138.5 | 100.0 | 9.440 | 11.134 |
| Clean OR (`N = 622`) | Always-16 Hz + Sleep Gate | 135.7 | 94.8 | 9.443 | 11.014 |
| Clean OR (`N = 622`) | WearBP Causal Low-Power | 169.3 | 94.9 | 9.405 | 10.997 |
| Clean OR (`N = 622`) | WearBP Causal Matched | 201.2 | 94.9 | 9.394 | 10.985\* |
| 30% Wrist Artifacts (3 seeds) | Fixed 25 Hz (Ungated) | 208.3 | 100.0 | 11.063 (±0.007) | 14.409 |
| 30% Wrist Artifacts (3 seeds) | Fixed 25 Hz + Post-Acq SQI | 200.3 | 74.8 | 10.217 (±0.018) | 12.098 |
| 30% Wrist Artifacts (3 seeds) | Fixed 25 Hz + Sleep SQI | 172.9 | 68.7 | 10.109 (±0.014) | 11.774 |
| 30% Wrist Artifacts (3 seeds) | WearBP Causal Matched | 125.3 | 66.7 | 10.374 (±0.029) | 12.158 |
| 30% Wrist Artifacts (3 seeds) | Always-16 Hz + Sleep Gate | 115.3 | 66.7 | 10.403 (±0.028) | 12.158 |

\*Common active-window intersection (`94.9%` of frames) used for paired waveform MAE comparison (`10.985` vs. `11.047 mmHg`, `p = 0.004`). Power values are analytical estimates from MAX86141 + STM32U585 component datasheets.

---

## Datasets and Official Access Instructions

All experiments in this study use **six publicly available third-party datasets**. In compliance with their respective licenses and data-use agreements, raw physiological recordings are **not redistributed** in this repository and should be obtained directly from their official sources below:

| # | Dataset | Setting / Cohort Scope Used in Paper | Role in Evaluation | Official Source / DOI |
| :-: | :--- | :--- | :--- | :--- |
| 1 | **VitalDB** (Lee *et al.*, *Sci. Data*, 2022) | Operating room (bedside PPG + radial ABP); 3,050 unique patients / 3,153 valid cases (3,950 h) after ABP QC; strictly patient-disjoint SHA-256 splits (Stage A: 1,499; Stage B: 359; Val: 285; Cal: 285; **Test: 622 patients / 4,186 segments**) | Primary training, calibration, strictly causal benchmark & semi-synthetic stress test | [VitalDB Portal](https://vitaldb.net/) \| [doi:10.1038/s41597-022-01411-5](https://doi.org/10.1038/s41597-022-01411-5) |
| 2 | **WF-PPG** (Ho *et al.*, *Sci. Data*, 2025) | Wrist-finger bench (20-bit green PPG + cuff); 27 subjects, 3,831 windows (62.8% perturbed strap/contact) | External perturbation benchmark & real wrist-artifact donor pool | [doi:10.1038/s41597-025-04453-7](https://doi.org/10.1038/s41597-025-04453-7) |
| 3 | **CP-PPG** (Liang *et al.*, Figshare, 2025) | Contact-pressure bench (400 Hz PPG, 30–80 mmHg graded force); 140 subjects, 832 graded windows | External graded contact-force abstention audit | [doi:10.6084/m9.figshare.29097578](https://doi.org/10.6084/m9.figshare.29097578) |
| 4 | **PPG-BP** (Liang *et al.*, *Sci. Data*, 2018) | Outpatient clinic (1,000 Hz `3 × 2.1 s` PPG + cuff); 219 subjects across 4 hypertension grades | External uncalibrated hypertension-stratum failure audit | [doi:10.1038/sdata.2018.20](https://doi.org/10.1038/sdata.2018.20) |
| 5 | **Hospital Clínic de Barcelona SICU** (Marrero Garcia *et al.*, PhysioNet, 2026) | Surgical ICU (Philips 125 Hz PLETH + ABP); 61 paired records, 17,526 windows | Zero-shot cross-hospital ICU generalization (40-s cal.) | [doi:10.13026/hgz9-s056](https://doi.org/10.13026/hgz9-s056) |
| 6 | **MIMIC-III Waveform Database Matched Subset** (Moody *et al.*, PhysioNet, 2020) | Adult ICU (125 Hz PPG + ABP); 36 patients, 6,557 windows | Zero-shot cross-hospital ICU generalization (40-s cal.) | [doi:10.13026/c2294b](https://doi.org/10.13026/c2294b) |

---

## Planned Code Release Structure

Upon acceptance/publication, the full codebase will be uploaded with the following layout:

```text
WearBP/
├── configs/                 # Patient-disjoint split hashes & locked calibration thresholds
├── wearbp/
│   ├── data/                # Causal Butterworth anti-aliasing & dataset loaders (6 cohorts)
│   ├── models/              # Shared 128-pt dual-rate polyphase estimator & 1,914-param controller
│   └── causal_engine/       # Strictly causal two-level replay engine & unit-test suite
├── scripts/
│   ├── train_stage_a.py     # Shared 16/64-Hz estimator training (1,499 patients)
│   ├── train_stage_b.py     # Causal controller & next-frame variant training (359 patients)
│   ├── run_causal_audit.py  # 622-patient causal benchmark, 3-seed stress test & INT8/16 audit
│   └── eval_external.py     # Zero-shot external evaluation (WF-PPG, CP-PPG, PPG-BP, ICU)
└── README.md
```

---

## Acknowledgment

Supported by the Computing Power Resource of the Future Experiment Center of Zhejiang Gongshang University.

---

## Contact

For questions regarding the manuscript or dataset preprocessing details, please contact:
- **Lingjie Li**: `lilingjieai@163.com`
- **Weiyang Wang** (Corresponding Author): `weiyang.wang@pop.zjgsu.edu.cn`

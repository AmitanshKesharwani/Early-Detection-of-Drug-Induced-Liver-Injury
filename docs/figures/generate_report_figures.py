"""
docs/figures/generate_report_figures.py
=======================================
Generate all 11 technical/architecture diagrams and 6 data-driven quantitative
figures for `docs/FINAL_PROJECT_REPORT.{md,docx,pdf}` in both editable `.svg`
and 300-DPI `.png` formats under `docs/figures/`.

All quantitative plots read directly from the frozen repository artifacts under
`data/processed/` and `data/raw/`.
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
FIG_DIR = Path(__file__).resolve().parent


def _save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    fc: str = "#EEF4FA",
    ec: str = "#2B5B84",
    fontsize: float = 8.5,
    bold: bool = False,
    lw: float = 1.4,
    ls: str = "-",
) -> tuple[float, float, float, float]:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color="#111827",
        family="DejaVu Sans",
    )
    return (x, y, w, h)


def _arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = "#374151",
    lw: float = 1.4,
    ls: str = "-",
    label: str = "",
    lx: float | None = None,
    ly: float | None = None,
) -> None:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.3,head_length=0.5", color=color, lw=lw, linestyle=ls),
    )
    if label:
        tx = (x1 + x2) / 2 if lx is None else lx
        ty = (y1 + y2) / 2 if ly is None else ly
        ax.text(tx, ty, label, ha="center", va="center", fontsize=7.5, color="#374151")


def _new_canvas(w: float = 12, h: float = 6.2, title: str = "") -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    if title:
        ax.text(0.5, 0.97, title, ha="center", va="top", fontsize=11.5, fontweight="bold", color="#111827")
    return fig, ax


# ---------------------------------------------------------------------------
# 11 Technical & Architecture Diagrams
# ---------------------------------------------------------------------------


def make_diagrams() -> None:
    # Fig 1: End-to-end research workflow (Steps 0-10.1)
    fig, ax = _new_canvas(12.5, 6.2, "End-to-End Research Workflow (Steps 0–10.1)")
    _box(ax, 0.03, 0.72, 0.16, 0.17, "Steps 0–1\nEnv & DILIrank 2.0\nLabels (1,336 -> 982\n+ 354 ambig)", fc="#E8F1F8")
    _box(ax, 0.23, 0.72, 0.17, 0.17, "Steps 2–4\nPubChem Lookup\n& Scope Filter\n(-171 -> 1,165)", fc="#E8F1F8")
    _box(ax, 0.44, 0.72, 0.17, 0.17, "Steps 5–6\nParent Extraction &\nCutoffs / Dedup\n(-> 1,090; 784 lab)", fc="#E8F1F8")
    _box(ax, 0.65, 0.72, 0.16, 0.17, "Step 7\nLabel-Blind\nFeatures\n(from smiles_model)", fc="#E8F1F8")
    _box(ax, 0.84, 0.72, 0.14, 0.17, "Step 8\nFrozen Splits\nDev 628 / Lock 156\nTemp 661 / 123", fc="#FEF3C7", ec="#B45309")

    _arrow(ax, 0.19, 0.805, 0.23, 0.805)
    _arrow(ax, 0.40, 0.805, 0.44, 0.805)
    _arrow(ax, 0.61, 0.805, 0.65, 0.805)
    _arrow(ax, 0.81, 0.805, 0.84, 0.805)

    _box(ax, 0.03, 0.40, 0.21, 0.18, "Steps 9.4–9.7\nLGBM Baselines (E1–E13)\nE12 RDKit Path + Platt\nNested Tuning Rejected", fc="#ECFDF5", ec="#047857")
    _box(ax, 0.28, 0.40, 0.21, 0.18, "Steps 9.8B–9.9\n6 Model Families &\n6 Representations (36 cand.)\necfp4_desc + ET Leads", fc="#ECFDF5", ec="#047857")
    _box(ax, 0.53, 0.40, 0.21, 0.18, "Step 9.10\nSelection-Aware CV\nT90% Thresholds, AD\n& Robustness Audit", fc="#ECFDF5", ec="#047857")
    _box(ax, 0.78, 0.40, 0.20, 0.18, "Step 9.11\nProtocol Freeze &\nLocked Test (n=156)\nAUROC 0.6895", fc="#FCE7F3", ec="#9D174D", bold=True)

    _arrow(ax, 0.91, 0.72, 0.91, 0.63)
    _arrow(ax, 0.91, 0.63, 0.135, 0.63)
    _arrow(ax, 0.135, 0.63, 0.135, 0.58)
    _arrow(ax, 0.24, 0.49, 0.28, 0.49)
    _arrow(ax, 0.49, 0.49, 0.53, 0.49)
    _arrow(ax, 0.74, 0.49, 0.78, 0.49)

    _box(ax, 0.12, 0.08, 0.25, 0.19, "Step 9.12\nCorrected New-Drug Holdout\nTrain 661 -> Test 123\nAUROC 0.6214, ECE 0.3669", fc="#FCE7F3", ec="#9D174D", bold=True)
    _box(ax, 0.42, 0.08, 0.25, 0.19, "Step 10\nClass-Imbalance Benchmark\n5 ET_0 Variants (661 only)\nBalancing Did Not Improve", fc="#ECFDF5", ec="#047857")
    _box(ax, 0.72, 0.08, 0.25, 0.19, "Step 10.1\nRead-Only Provenance Audit\nis_new_v2 = (Comment=='New')\n34.8 pp Raw Source Shift", fc="#F3E8FF", ec="#6B21A8", bold=True)

    _arrow(ax, 0.88, 0.40, 0.88, 0.32)
    _arrow(ax, 0.88, 0.32, 0.245, 0.32)
    _arrow(ax, 0.245, 0.32, 0.245, 0.27)
    _arrow(ax, 0.37, 0.175, 0.42, 0.175)
    _arrow(ax, 0.67, 0.175, 0.72, 0.175)
    _save(fig, "fig01_research_workflow")

    # Fig 2: Dataset acquisition, label construction, and preprocessing pipeline
    fig, ax = _new_canvas(12, 5.8, "Dataset Acquisition, Label Construction & Molecular Standardization Pipeline")
    _box(ax, 0.03, 0.65, 0.20, 0.22, "FDA DILIrank 2.0\nSheet: 'version 2'\n1,336 raw records\n(217/351/414/354)", fc="#E8F1F8", bold=True)
    _box(ax, 0.28, 0.73, 0.20, 0.15, "Binary Labeled\n982 rows (568 pos, 414 neg)\nis_new_v2 = (Comment=='New')\n169 New / 813 Older", fc="#ECFDF5", ec="#047857")
    _box(ax, 0.28, 0.50, 0.20, 0.15, "Ambiguous Excluded\n354 rows -> ambiguous_drugs.csv\nNever used in binary\ntraining or testing", fc="#FEE2E2", ec="#991B1B")
    _arrow(ax, 0.23, 0.79, 0.28, 0.80)
    _arrow(ax, 0.23, 0.71, 0.28, 0.58)

    _box(ax, 0.53, 0.65, 0.20, 0.22, "PubChem + Scope Filter\nManual aliases.csv\n-171 excluded (biologics,\ninorganics, radiotracers)\n-> 1,165 in-scope", fc="#E8F1F8")
    _arrow(ax, 0.48, 0.80, 0.53, 0.78)
    _arrow(ax, 0.48, 0.58, 0.53, 0.72, ls="--")

    _box(ax, 0.77, 0.65, 0.20, 0.22, "Step 5 Standardization\nLargest organic fragment\n4 counterion overrides\nsmiles_model = notaut\n(tautomerization rejected)", fc="#E8F1F8")
    _arrow(ax, 0.73, 0.76, 0.77, 0.76)

    _box(ax, 0.25, 0.14, 0.28, 0.26, "Step 6 Cutoffs & Dedup\n-55 MW > 1000 Da\n-2 label conflicts (Amphetamine)\n-18 same-label duplicates\n-> 1,090 parents_final.csv", fc="#FEF3C7", ec="#B45309", bold=True)
    _arrow(ax, 0.87, 0.65, 0.87, 0.48)
    _arrow(ax, 0.87, 0.48, 0.39, 0.48)
    _arrow(ax, 0.39, 0.48, 0.39, 0.40)

    _box(ax, 0.59, 0.22, 0.35, 0.16, "Final Modeling Cohort: 784 Labeled\n(509 pos / 275 neg; 64.92% pos)\n661 Older (70.20%) | 123 New (36.59%)", fc="#ECFDF5", ec="#047857", bold=True)
    _box(ax, 0.59, 0.05, 0.35, 0.12, "Ambiguous Retained Separately: 306\n(186 Older + 120 New; excluded)", fc="#FEE2E2", ec="#991B1B")
    _arrow(ax, 0.53, 0.30, 0.59, 0.30)
    _arrow(ax, 0.53, 0.18, 0.59, 0.11)
    _save(fig, "fig02_data_pipeline")

    # Fig 3: Frozen cohort construction & orthogonal role vs temporal_role
    fig, ax = _new_canvas(11.5, 5.8, "Frozen Cohort Construction: Orthogonal `role` vs `temporal_role` in splits.csv")
    _box(ax, 0.04, 0.68, 0.26, 0.20, "784 Labeled Drugs\n508 g_lock components\n(union of g_fp & g_cluster;\ng_scaffold excluded)", fc="#E8F1F8", bold=True)
    _box(ax, 0.04, 0.16, 0.26, 0.20, "306 Ambiguous Drugs\nrole = 'ambiguous'\ntemporal_role = NaN\nExcluded from all splits", fc="#FEE2E2", ec="#991B1B")

    _box(ax, 0.36, 0.74, 0.25, 0.14, "role = 'dev' (n = 628)\n408 pos / 220 neg (65.0%)\ncv_random / scaffold / cluster", fc="#ECFDF5", ec="#047857", bold=True)
    _box(ax, 0.36, 0.52, 0.25, 0.14, "role = 'locked_test' (n = 156)\n101 pos / 55 neg (64.7%)\ng_lock Fold 0 (Protected)", fc="#FCE7F3", ec="#9D174D", bold=True)
    _arrow(ax, 0.30, 0.80, 0.36, 0.81)
    _arrow(ax, 0.30, 0.74, 0.36, 0.59)

    _box(ax, 0.67, 0.74, 0.30, 0.16, "temporal_train (n = 661, is_new_v2=False)\n464 pos / 197 neg (70.20% pos)\n= 534 from dev + 127 from locked_test", fc="#FEF3C7", ec="#B45309", bold=True)
    _box(ax, 0.67, 0.46, 0.30, 0.20, "temporal_test (n = 123, is_new_v2=True)\n45 pos / 78 neg (36.59% pos)\n= 94 from dev + 29 from locked_test\n(Version addition flag, not approval date)", fc="#FCE7F3", ec="#9D174D", bold=True)
    _arrow(ax, 0.61, 0.83, 0.67, 0.83, label="534")
    _arrow(ax, 0.61, 0.76, 0.67, 0.60, label="94")
    _arrow(ax, 0.61, 0.61, 0.67, 0.78, label="127")
    _arrow(ax, 0.61, 0.55, 0.67, 0.53, label="29")

    _box(ax, 0.36, 0.14, 0.61, 0.22, "Critical Implication for Step 9.12:\nBecause 94/123 temporal_test drugs are inside dev (n=628), Step 9.11's final_dev_model.joblib\ncannot be reused on temporal_test. Step 9.12 retrains ET_0 from scratch on temporal_train (n=661)\nand discloses the 29-drug overlap with Step 9.11 locked_test.", fc="#F3E8FF", ec="#6B21A8")
    _save(fig, "fig03_cohort_architecture")

    # Fig 4: Feature extraction architecture
    fig, ax = _new_canvas(11.5, 5.2, "Molecular Feature Extraction & Training-Fold-Only Preprocessing Architecture")
    _box(ax, 0.03, 0.36, 0.18, 0.26, "smiles_model\n(non-tautomerized\nparent SMILES)\nLabel-blind input", fc="#E8F1F8", bold=True)
    _box(ax, 0.26, 0.55, 0.23, 0.22, "Morgan ECFP4\nradius=2, 2048 bits\nchirality=False\nmorgan_0000..2047\n(unscaled binary bits)", fc="#ECFDF5", ec="#047857")
    _box(ax, 0.26, 0.20, 0.23, 0.24, "RDKit 2D Descriptors\n217 Descriptors\nCalcMolDescriptors(mol)\ninf -> NaN; unscaled\ndesc_<name>", fc="#ECFDF5", ec="#047857")
    _arrow(ax, 0.21, 0.53, 0.26, 0.66)
    _arrow(ax, 0.21, 0.45, 0.26, 0.32)

    _box(ax, 0.54, 0.36, 0.16, 0.26, "Concatenation\necfp4_desc\n2,265 raw features\n(2,048 + 217)", fc="#FEF3C7", ec="#B45309", bold=True)
    _arrow(ax, 0.49, 0.66, 0.54, 0.54)
    _arrow(ax, 0.49, 0.32, 0.54, 0.44)

    _box(ax, 0.74, 0.25, 0.23, 0.48, "RepresentationPreprocessor\n(Fitted on Training Fold ONLY)\n\n1. SimpleImputer(strategy='median')\n   on 217 descriptor cols only\n\n2. TrainFitColumnSelector\n   drops constant & exact-dup cols\n   (2,265 -> 2,166 dev / 2,149 temp)\n   No feature scaling applied", fc="#F3E8FF", ec="#6B21A8", bold=True)
    _arrow(ax, 0.70, 0.49, 0.74, 0.49)
    _save(fig, "fig04_feature_architecture")

    # Fig 5: Nested CV architecture
    fig, ax = _new_canvas(12, 5.6, "Nested Cross-Validation, Cross-Fitted Platt Calibration & Threshold Selection")
    _box(ax, 0.03, 0.38, 0.15, 0.24, "Cohort Data\n(Dev n=628 or\nTempTrain n=661)\n5 Seeds (42–46)", fc="#E8F1F8", bold=True)
    _box(ax, 0.22, 0.56, 0.22, 0.24, "Outer Training Partition\n(4/5 folds; ~502 or ~529)\n5 Inner StratifiedGroupKFold\nfolds (g_fp/scaffold/cluster/lock)", fc="#ECFDF5", ec="#047857")
    _box(ax, 0.22, 0.14, 0.22, 0.20, "Outer Validation Fold\n(1/5 fold; untouched during\nselection, preprocessing,\ncalibration, threshold fit)", fc="#FCE7F3", ec="#9D174D", bold=True)
    _arrow(ax, 0.18, 0.54, 0.22, 0.66)
    _arrow(ax, 0.18, 0.45, 0.22, 0.24)

    _box(ax, 0.49, 0.62, 0.22, 0.20, "Inner Loop\n1. Train-fold Preprocessor\n2. Fit candidate(s)\n3. Select by mean inner AUROC\n-> inner_oof_raw", fc="#ECFDF5", ec="#047857")
    _box(ax, 0.49, 0.36, 0.22, 0.20, "Cross-Fit Platt & Threshold\ncross_fit_platt (eps=1e-6)\n-> inner_oof_cf_platt\nSelect T90% (max Spec | Sens>=0.90)", fc="#FEF3C7", ec="#B45309")
    _arrow(ax, 0.44, 0.72, 0.49, 0.72)
    _arrow(ax, 0.60, 0.62, 0.60, 0.56)

    _box(ax, 0.76, 0.36, 0.21, 0.44, "Outer Refit & Evaluation\n1. Fit Preprocessor on outer-train\n2. Refit winner on outer-train\n3. Fit final Platt on inner_oof_raw\n4. Predict ONCE on outer-val\n5. Apply frozen fold threshold", fc="#F3E8FF", ec="#6B21A8", bold=True)
    _arrow(ax, 0.71, 0.72, 0.76, 0.68)
    _arrow(ax, 0.71, 0.46, 0.76, 0.46)
    _arrow(ax, 0.44, 0.24, 0.865, 0.24)
    _arrow(ax, 0.865, 0.24, 0.865, 0.36)
    _save(fig, "fig05_nested_cv_architecture")

    # Fig 6: Final selected model architecture
    fig, ax = _new_canvas(12, 5.0, "Final Selected Model Architecture (ecfp4_desc + Extra Trees ET_0 + Platt + T90% + AD)")
    _box(ax, 0.03, 0.36, 0.16, 0.28, "Input Drug\nsmiles_model\nECFP4 (2048b)\n+ RDKit 2D (217)", fc="#E8F1F8", bold=True)
    _box(ax, 0.23, 0.36, 0.17, 0.28, "Preprocessor\nMedian Imputer\n+ Column Selector\n(2,166 dev /\n2,149 temp cols)", fc="#ECFDF5", ec="#047857")
    _box(ax, 0.44, 0.36, 0.17, 0.28, "Extra Trees (ET_0)\n500 trees, sqrt,\nmin_samples_leaf=2,\nclass_weight=None\n-> raw_prob", fc="#FEF3C7", ec="#B45309", bold=True)
    _box(ax, 0.65, 0.36, 0.16, 0.28, "Platt Calibrator\nLogisticRegression\non clipped logit\n(eps=1e-6)\n-> cal_prob", fc="#F3E8FF", ec="#6B21A8")
    _box(ax, 0.85, 0.48, 0.13, 0.22, "Decision Rule\ncal_prob >= thr_s90\n(0.5012 dev /\n0.5471 temp)", fc="#FCE7F3", ec="#9D174D", bold=True)
    _box(ax, 0.85, 0.14, 0.13, 0.24, "Applicability Domain\nMax ECFP4 Tanimoto\nto train >= p10\n(0.2321 / 0.2449)", fc="#E8F1F8")

    _arrow(ax, 0.19, 0.50, 0.23, 0.50)
    _arrow(ax, 0.40, 0.50, 0.44, 0.50)
    _arrow(ax, 0.61, 0.50, 0.65, 0.50)
    _arrow(ax, 0.81, 0.54, 0.85, 0.58)
    _arrow(ax, 0.11, 0.36, 0.11, 0.26)
    _arrow(ax, 0.11, 0.26, 0.85, 0.26)
    _save(fig, "fig06_final_model_architecture")

    # Fig 7: Model selection and benchmarking workflow
    fig, ax = _new_canvas(12, 4.8, "Model Selection & Benchmarking Progression (Steps 9.4–9.10, Dev n=628 Only)")
    stages = [
        ("Step 9.4\nLGBM Baselines\nE1–E5 (E3 ref)\nCluster 0.6362", "#E8F1F8"),
        ("Step 9.5\nE3 Nested HP\nTuning Rejected\nCluster 0.6250", "#FEE2E2"),
        ("Steps 9.6.2–9.6.5\nE6–E13 + Platt\nE12 RDKit Path\nCluster 0.6725", "#ECFDF5"),
        ("Step 9.7\nE12 Nested HP\nTuning Rejected\nCluster 0.6721", "#FEE2E2"),
        ("Step 9.8B\n6 Model Families\nET & RF Lead E12\nCluster 0.6800", "#FEF3C7"),
        ("Step 9.9\n6 Reps x 3 Fam\necfp4_desc + ET\nCluster 0.6915", "#ECFDF5"),
        ("Step 9.10\nSelection-Aware\n36 Cand. + T90%\nCluster 0.6720", "#F3E8FF"),
    ]
    x0 = 0.02
    w = 0.12
    gap = 0.02
    for i, (txt, fc) in enumerate(stages):
        xi = x0 + i * (w + gap)
        _box(ax, xi, 0.32, w, 0.36, txt, fc=fc, fontsize=7.6, bold=(i in (2, 5, 6)))
        if i < len(stages) - 1:
            _arrow(ax, xi + w, 0.50, xi + w + gap, 0.50)
    _save(fig, "fig07_selection_benchmark_workflow")

    # Fig 8: Locked-test evaluation protocol (Step 9.11)
    fig, ax = _new_canvas(11.5, 4.8, "Step 9.11 Locked-Test Evaluation Protocol (Strict Pre-Registered Freeze)")
    _box(ax, 0.03, 0.34, 0.27, 0.36, "Phase 1: Protocol Freeze\n(Dev n=628 & Step 9.9/9.10 only)\nSelect ecfp4_desc + ET_0\n(grand mean inner AUROC 0.7246)\nSave frozen_protocol.json + SHA-256", fc="#ECFDF5", ec="#047857", bold=True)
    _box(ax, 0.36, 0.34, 0.28, 0.36, "Phase 2: Final Dev Model Fit\n5-fold g_lock OOF on n=628\n-> cross_fit_platt -> T90%=0.5012\n-> AD p10=0.2321 -> final ET_0\nSave final_dev_model.joblib + SHA-256", fc="#FEF3C7", ec="#B45309", bold=True)
    _box(ax, 0.70, 0.34, 0.27, 0.36, "Phase 3: Single Evaluation\nVerify Phase 1 & 2 SHA-256s\nScore locked_test (n=156) ONCE\nNo post-hoc tuning\nAUROC 0.6895 | Sens 0.9406", fc="#FCE7F3", ec="#9D174D", bold=True)
    _arrow(ax, 0.30, 0.52, 0.36, 0.52, label="SHA gate")
    _arrow(ax, 0.64, 0.52, 0.70, 0.52, label="SHA gate")
    _save(fig, "fig08_locked_test_protocol")

    # Fig 9: Version-based new-drug evaluation protocol (Step 9.12)
    fig, ax = _new_canvas(12, 5.4, "Step 9.12 Version-Based New-Drug Evaluation Protocol & Leakage Correction")
    _box(ax, 0.03, 0.58, 0.42, 0.26, "Why Step 9.11 Model Could Not Be Reused:\n94 / 123 temporal_test drugs have role='dev'\n-> inside final_dev_model.joblib (n=628).\nReusing Step 9.11 weights would leak 76.4% of test!", fc="#FEE2E2", ec="#991B1B", bold=True)
    _box(ax, 0.52, 0.58, 0.45, 0.26, "Step 9.12 Overlap Disclosure:\n29 / 123 temporal_test drugs had role='locked_test'\n(previously evaluated in Step 9.11).\n0 / 123 enter temporal_train (n=661).", fc="#F3E8FF", ec="#6B21A8")

    _box(ax, 0.03, 0.14, 0.28, 0.30, "Phase 1: Freeze Architecture\necfp4_desc + ET_0 (from 9.11)\nCohort: temporal_train (n=661)\nSave frozen_temporal_protocol.json", fc="#ECFDF5", ec="#047857", bold=True)
    _box(ax, 0.36, 0.14, 0.28, 0.30, "Phase 2: Retrain on n=661\ncv_temporal_s42 (5-fold g_lock)\n-> T90%=0.5471, AD p10=0.2449\n-> final Platt + ET_0 (2,149 cols)", fc="#FEF3C7", ec="#B45309", bold=True)
    _box(ax, 0.69, 0.14, 0.28, 0.30, "Phase 3: Score temporal_test\n(n=123, is_new_v2=True, 36.6% pos)\nAUROC 0.6214 | Sens 0.9333\nSpec 0.1795 | ECE 0.3669", fc="#FCE7F3", ec="#9D174D", bold=True)
    _arrow(ax, 0.31, 0.29, 0.36, 0.29)
    _arrow(ax, 0.64, 0.29, 0.69, 0.29)
    _save(fig, "fig09_temporal_protocol_correction")

    # Fig 10: Step 10 class-imbalance benchmark architecture
    fig, ax = _new_canvas(12, 5.4, "Step 10 Class-Imbalance Benchmark Architecture (temporal_train n=661 ONLY)")
    _box(ax, 0.03, 0.38, 0.18, 0.26, "temporal_train (n=661)\n464 pos / 197 neg\n(70.20% pos)\n5 Seeds: cv_temporal_s42..46\n(123 test untouched)", fc="#E8F1F8", bold=True)
    cands = [
        ("A_baseline: class_weight=None, no resampling", "#ECFDF5"),
        ("B_balanced: class_weight='balanced'", "#FEF3C7"),
        ("C_balanced_subsample: class_weight='balanced_subsample' (==B)", "#FEF3C7"),
        ("D_undersample: fold-local majority undersampling", "#E8F1F8"),
        ("E_oversample: fold-local minority oversampling", "#E8F1F8"),
    ]
    for i, (txt, fc) in enumerate(cands):
        yi = 0.74 - i * 0.16
        _box(ax, 0.27, yi, 0.38, 0.11, txt, fc=fc, fontsize=8.0)
        _arrow(ax, 0.21, 0.51, 0.27, yi + 0.055)
        _arrow(ax, 0.65, yi + 0.055, 0.71, 0.51)
    _box(ax, 0.71, 0.28, 0.26, 0.44, "Paired Nested Evaluation\n750 ET_0 fits (train-fold only)\ncross_fit_platt calibration\n5 operating points:\nT90, T85, max_bal_acc,\nmax_mcc, 0.50\nResult: A_baseline #1", fc="#F3E8FF", ec="#6B21A8", bold=True)
    _save(fig, "fig10_imbalance_benchmark_arch")

    # Fig 11: Distribution shift conceptual diagram
    fig, ax = _new_canvas(12, 4.8, "Conceptual Distinction: Prior-Probability Shift vs Covariate Shift vs Concept Shift")
    _box(ax, 0.04, 0.20, 0.28, 0.62, "1. Prior-Probability Shift\nP(Y) changes; P(X|Y) fixed\n\nObserved in DILIrank 2.0:\n70.20% pos -> 36.59% pos\n(-33.61 pp)\n\nEffect: shifts calibration\nintercept (-1.2407) & AUPRC,\nbut leaves AUROC invariant\nif P(X|Y) is unchanged", fc="#FEF3C7", ec="#B45309")
    _box(ax, 0.36, 0.20, 0.28, 0.62, "2. Covariate Shift\nP(X) changes; P(Y|X) fixed\n\nCandidate Indicator:\nOutside AD p10 increases\nfrom 17.9% (locked test)\nto 32.5% (temporal holdout)\n\nEffect: tree models extrapolate\npoorly in sparse novel regions", fc="#E8F1F8", ec="#2B5B84")
    _box(ax, 0.68, 0.20, 0.28, 0.62, "3. Concept Shift\nP(Y|X) changes\n\nPotential Sources:\nNew drug modalities/targets,\nevolving FDA labeling criteria,\nRevised vs New curation\n\nEffect: lowers AUROC\n(0.6895 -> 0.6214) even\nwithin similar scaffolds", fc="#FCE7F3", ec="#9D174D")
    _save(fig, "fig11_distribution_shift_concepts")


# ---------------------------------------------------------------------------
# 6 Data-Driven Quantitative Figures
# ---------------------------------------------------------------------------


def make_charts() -> None:
    # Fig 12: Dataset construction waterfall + raw DILIrank 2.0 breakdown
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    stages = ["Raw\nv2", "Scope\nFilter", "MW\n<=1000", "Dedup/\nConflict", "Final\nLabeled"]
    pos_counts = [568, 532, 519, 509, 509]
    neg_counts = [414, 311, 284, 275, 275]
    amb_counts = [354, 322, 307, 306, 0]
    x = np.arange(len(stages))
    axes[0].bar(x, pos_counts, label="Positive (vMost+vLess)", color="#DC2626", alpha=0.85)
    axes[0].bar(x, neg_counts, bottom=pos_counts, label="Negative (vNo)", color="#2563EB", alpha=0.85)
    axes[0].bar(x, amb_counts, bottom=np.array(pos_counts) + np.array(neg_counts), label="Ambiguous (excluded)", color="#9CA3AF", alpha=0.85)
    for i in range(len(stages)):
        tot = pos_counts[i] + neg_counts[i] + amb_counts[i]
        axes[0].text(i, tot + 18, str(tot), ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(stages)
    axes[0].set_ylabel("Number of Drugs")
    axes[0].set_title("Dataset Construction Waterfall (1,336 -> 784 Labeled)")
    axes[0].set_ylim(0, 1480)
    axes[0].legend(fontsize=8)

    cats = ["vMost", "vLess", "vNo", "Ambiguous"]
    unchanged = [192, 278, 294, 223]
    revised = [4, 45, 0, 0]
    new_v2 = [21, 28, 120, 131]
    xc = np.arange(len(cats))
    w = 0.26
    axes[1].bar(xc - w, unchanged, width=w, label="Unchanged (987)", color="#2563EB")
    axes[1].bar(xc, revised, width=w, label="Revised (49)", color="#F59E0B")
    axes[1].bar(xc + w, new_v2, width=w, label="New (300)", color="#10B981")
    axes[1].set_xticks(xc)
    axes[1].set_xticklabels(cats)
    axes[1].set_ylabel("Raw Record Count")
    axes[1].set_title("Raw DILIrank 2.0 Categories by Comment (n=1,336)")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    _save(fig, "fig12_dataset_waterfall")

    # Fig 13: Existing vs New prevalence comparison (Raw -> Final)
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    groups = ["Raw Unchanged\n(n=764 lab)", "Raw Unchanged+Revised\n(n=813 lab)", "Final temporal_train\n(n=661 lab)", "Raw New\n(n=169 lab)", "Final temporal_test\n(n=123 lab)"]
    rates = [470 / 764 * 100, 519 / 813 * 100, 464 / 661 * 100, 49 / 169 * 100, 45 / 123 * 100]
    colors = ["#3B82F6", "#2563EB", "#1D4ED8", "#10B981", "#047857"]
    bars = ax.bar(np.arange(len(groups)), rates, color=colors, width=0.58)
    for b, r in zip(bars, rates):
        ax.text(b.get_x() + b.get_width() / 2, r + 1.5, f"{r:.2f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels(groups, fontsize=8.5)
    ax.set_ylabel("Positive Class Prevalence (%)")
    ax.set_ylim(0, 82)
    ax.set_title("Positive DILI Prevalence: Existing vs New Drugs (Raw Source to Final Cohort)")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    _save(fig, "fig13_prevalence_comparison")

    # Fig 14: Model progression across schemes + Step 9.9 representation heatmap
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    stages_lbl = ["9.4 E3\nLGBM", "9.6.5 E12\nLGBM+Platt", "9.8B E12\nET+Platt", "9.9 ecfp4_desc\nET+Platt", "9.10 Sel-Aware\n36 Cand."]
    rand_v = [0.7106, 0.7346, 0.7499, 0.7710, 0.7553]
    scaf_v = [0.6820, 0.7122, 0.7210, 0.7458, 0.7333]
    clus_v = [0.6362, 0.6725, 0.6770, 0.6915, 0.6720]
    xs = np.arange(len(stages_lbl))
    axes[0].plot(xs, rand_v, marker="o", lw=2, label="cv_random")
    axes[0].plot(xs, scaf_v, marker="s", lw=2, label="cv_scaffold")
    axes[0].plot(xs, clus_v, marker="^", lw=2, label="cv_cluster")
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(stages_lbl, fontsize=8)
    axes[0].set_ylabel("Mean 5-Seed AUROC")
    axes[0].set_title("Development AUROC Progression (Dev n=628)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8.5)

    df99 = pd.read_csv(ROOT / "data" / "processed" / "step99" / "metrics_seedagg.csv")
    clus99 = df99[(df99["scheme"] == "cv_cluster") & (df99["calibration"] == "platt")].pivot(index="representation", columns="family", values="auroc_mean")
    reps = ["ecfp4_desc", "rdkit_path", "ecfp4", "ecfp6", "maccs", "descriptors"]
    fams = ["et", "rf", "lgbm"]
    mat = clus99.loc[reps, fams].to_numpy()
    im = axes[1].imshow(mat, cmap="YlGnBu", vmin=0.59, vmax=0.70)
    axes[1].set_xticks(np.arange(len(fams)))
    axes[1].set_xticklabels(["Extra Trees", "Random Forest", "LightGBM"])
    axes[1].set_yticks(np.arange(len(reps)))
    axes[1].set_yticklabels(reps)
    for i in range(len(reps)):
        for j in range(len(fams)):
            axes[1].text(j, i, f"{mat[i, j]:.4f}", ha="center", va="center", fontsize=8.5, color="black" if mat[i, j] < 0.665 else "white")
    axes[1].set_title("Step 9.9 cv_cluster Mean AUROC (Rep x Family)")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    plt.tight_layout()
    _save(fig, "fig14_model_and_rep_progression")

    # Fig 15: Step 9.10 threshold sensitivity-specificity trade-off
    df910 = pd.read_csv(ROOT / "data" / "processed" / "step910" / "threshold_tradeoff_summary.csv")
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    for scheme, marker in [("cv_random", "o"), ("cv_scaffold", "s"), ("cv_cluster", "^")]:
        sub = df910[(df910["scheme"] == scheme) & (df910["operating_point"] != "thr_050")].copy()
        ax.plot(sub["outer_specificity_mean"], sub["outer_sensitivity_mean"], marker=marker, lw=2, label=scheme)
        for _, r in sub.iterrows():
            ax.annotate(r["operating_point"].replace("thr_s", "T") + "%", (r["outer_specificity_mean"] + 0.006, r["outer_sensitivity_mean"] - 0.008), fontsize=7.5)
    ax.axhline(0.90, color="red", linestyle="--", lw=1, label="90% sensitivity target")
    ax.set_xlabel("Outer Specificity (5-Seed Mean)")
    ax.set_ylabel("Outer Sensitivity (5-Seed Mean)")
    ax.set_title("Step 9.10 Selection-Aware Sensitivity vs Specificity Trade-Off (Dev n=628)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)
    plt.tight_layout()
    _save(fig, "fig15_threshold_tradeoff_step910")

    # Fig 16: Locked-test vs Temporal-holdout calibration & metric comparison
    b11 = pd.read_csv(ROOT / "data" / "processed" / "step911" / "locked_test_reliability_bins.csv")
    b12 = pd.read_csv(ROOT / "data" / "processed" / "step912" / "temporal_test_reliability_bins.csv")
    comp = pd.read_csv(ROOT / "data" / "processed" / "step912" / "cohort_comparison.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    v11 = b11["n"] > 0
    v12 = b12["n"] > 0
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    axes[0].plot(b11.loc[v11, "mean_pred"], b11.loc[v11, "frac_pos"], marker="o", lw=2, label="Step 9.11 Locked Test (ECE=0.0646)")
    axes[0].plot(b12.loc[v12, "mean_pred"], b12.loc[v12, "frac_pos"], marker="s", lw=2, label="Step 9.12 Temporal Holdout (ECE=0.3669)")
    axes[0].set_xlabel("Mean Predicted Probability")
    axes[0].set_ylabel("Observed Positive Fraction")
    axes[0].set_title("Reliability Diagrams: Locked Test vs Temporal Holdout")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    sel_m = ["AUROC", "AUPRC", "Sensitivity@T90%", "Specificity@T90%", "MCC@T90%", "ECE"]
    csub = comp.set_index("metric").loc[sel_m]
    xm = np.arange(len(sel_m))
    w = 0.26
    axes[1].bar(xm - w, csub["step911_dev_oof_n628"], width=w, label="9.11 Dev OOF (n=628)")
    axes[1].bar(xm, csub["step911_locked_test_n156"], width=w, label="9.11 Locked Test (n=156)")
    axes[1].bar(xm + w, csub["step912_temporal_holdout_n123"], width=w, label="9.12 Temporal (n=123)")
    axes[1].set_xticks(xm)
    axes[1].set_xticklabels(["AUROC", "AUPRC", "Sens@T90", "Spec@T90", "MCC@T90", "ECE"], rotation=20, ha="right", fontsize=8)
    axes[1].set_ylabel("Score")
    axes[1].set_title("Cross-Cohort Performance Comparison")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    _save(fig, "fig16_locked_vs_temporal_calibration")

    # Fig 17: Step 10 class-imbalance benchmark comparison
    s10 = pd.read_csv(ROOT / "data" / "processed" / "step10" / "seed_summary.csv")
    p10 = pd.read_csv(ROOT / "data" / "processed" / "step10" / "paired_comparisons.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    xc = np.arange(len(s10))
    axes[0].errorbar(xc, s10["auroc_cal_mean"], yerr=s10["auroc_cal_sd"], fmt="o-", capsize=4, lw=2, label="AUROC (mean±SD)")
    axes[0].errorbar(xc, s10["auprc_cal_mean"], yerr=s10["auprc_cal_sd"], fmt="s-", capsize=4, lw=2, label="AUPRC (mean±SD)")
    axes[0].set_xticks(xc)
    axes[0].set_xticklabels(s10["candidate_id"], rotation=20, ha="right", fontsize=8)
    axes[0].set_ylabel("Score")
    axes[0].set_title("Step 10 Class-Imbalance Benchmark (temporal_train n=661)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    psub = p10[p10["metric"].isin(["auroc_cal", "mcc_thr_050", "spec_thr_050", "sens_thr_050"])]
    piv = psub.pivot(index="candidate_id", columns="metric", values="mean_delta").loc[["B_balanced", "C_balanced_subsample", "D_undersample", "E_oversample"]]
    piv.plot(kind="bar", ax=axes[1])
    axes[1].axhline(0, color="k", lw=1)
    axes[1].set_title("Step 10 Paired Deltas vs A_baseline (5 Seeds)")
    axes[1].set_ylabel("Mean Paired Delta")
    axes[1].tick_params(axis="x", rotation=20, labelsize=8)
    axes[1].grid(axis="y", alpha=0.3)
    plt.tight_layout()
    _save(fig, "fig17_step10_imbalance_results")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    make_diagrams()
    make_charts()
    print(f"Generated 17 SVG+PNG pairs in {FIG_DIR}")


if __name__ == "__main__":
    main()

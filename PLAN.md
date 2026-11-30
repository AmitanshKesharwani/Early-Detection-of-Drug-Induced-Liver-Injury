# Plan

- **Labels**: DILIrank 2.0, positive = vMost + vLess, negative = vNo, ambiguous excluded. Final labeled set (after Step 6 corrections, Colestipol exclusion and Capreomycin exclusion): 784 drugs (509 positive, 275 negative); 306 ambiguous.
- **Success criteria**, fixed in advance:
  - The 95 % confidence interval of scaffold-split AUROC sits clearly above 0.5.
  - The model beats a dummy classifier.
  - The gap between random-split and scaffold-split results is reported.
  - AUPRC is compared against the positive rate of **64.92 %** (computed from `data/processed/parents_final.csv`: 509 / 784).
- **Split types and locked test set rule**: stratified locked test set (15-20 % of drugs), never used for tuning; also repeated stratified CV, repeated scaffold-group CV, and Butina cluster split.
- **No hyper-parameter tuning on the locked test set** ever.

## Temporal holdout (pre-registered, exploratory)
Drugs with is_new_v2 == True (added in DILIrank 2.0; 243 total in the final dataset, 123 labeled: 45 positive, 78 negative) form a temporal holdout. This is an **exploratory run** because the set is small: only 123 labeled new drugs. Run once, at the end, as a separate experiment: retrain from scratch on the 661 older labeled drugs (is_new_v2 False; 464 positive, 197 negative), choose hyperparameters only by cross-validation within those drugs, then score the 123 new drugs once. The class balance differs sharply (36.6 % positive for new drugs vs 70.2 % for older drugs, against 64.92 % overall), so AUROC is the headline metric and AUPRC is read against **0.366**, the new-drug positive rate, which serves as this holdout's own baseline. A dip is interpreted with caution: new drugs have shorter exposure histories, so no-concern labels may reflect little evidence.

The model uses `smiles_model` (= `parent_smiles_notaut`, no tautomer canonicalization) for all feature computation.

## Scope (pre-registered)
Scope is therapeutic small organic molecules. Exclusion is decided by what a drug is, never by its DILI label. Excluded categories: proteins, antibodies and biologic-scale peptides; oligonucleotides (antisense, siRNA); polymers, resins, mixtures, complexes, diagnostic kits and nanoparticles; diagnostic radiotracers (primary analysis only; a sensitivity analysis will include them); inorganic drugs with no carbon. Metal-containing organic complexes (for example platinum, gadolinium, gold, iron and cobalt compounds) are excluded as a chemistry class, regardless of label; simple Na, K, Ca, Mg and Li counterions are kept. After Step 5 (parent extraction), drugs whose parent molecular weight exceeds 1000 Da are excluded, with non-peptide natural products near the cutoff reviewed separately. All seven target drugs (isoniazid, rifampin, pyrazinamide, methotrexate, valproic acid, carbamazepine, phenytoin) must remain in the retained set; if any is excluded, stop and tell me. The 1000 Da parent-weight rule will be applied mechanically in Step 5 with no exceptions (including temsirolimus and fidaxomicin). Peptides of 5 or more residues are excluded even below 1000 Da, while short peptides (4 residues or fewer) and peptidomimetic protease inhibitors stay in scope. Inorganic salts without C-H or C-C bonds are excluded. Diagnostic dyes and contrast agents are kept in the primary dataset but flagged with diagnostic_agent = True for a sensitivity analysis. In Step 5, the parent is the largest organic fragment, but any drug whose two largest fragments are within a factor of 1.5 in heavy atoms must be listed for manual review (e.g., pyrvinium pamoate). A salt's parent must be checked against the counterion list; the heavy-atom rule can pick a large counterion over a small drug. Duplicates are collapsed by connectivity. Final in-scope counts established after Step 6 corrections and Colestipol exclusion (`data/processed/parents_final.csv`): 1,090 unique drugs total, of which 784 are labeled (509 positive, 275 negative; positive rate 64.92 %) and 306 are ambiguous. All 7 target drugs remain retained in scope. The label-conflict pair (Amphetamine sulfate / Dextroamphetamine sulfate) is dropped entirely and recorded in `review6_label_conflicts.csv`. Parent selection overrides are listed in `data/processed/parent_overrides.csv`.

## Splits (pre-registered)

**Population**: the 784 labeled drugs in `data/processed/parents_final.csv`. The 306 ambiguous drugs are assigned role `ambiguous` and appear in no split.

**Seeds**: 42, 43, 44, 45, 46.

**Groups** (computed on the labeled drugs; each group is then extended by union-find to merge identical-fingerprint groups and groups sharing a connectivity_key):

- `g_fp`: drugs with identical Morgan vector in `features_morgan.csv`, or the same `connectivity_key` in `parents_final.csv`.
- `g_scaffold`: Bemis-Murcko scaffold of `smiles_model` via `MurckoScaffold.MurckoScaffoldSmiles(includeChirality=False)`; acyclic drugs are singletons and are never placed in one shared empty-scaffold group.
- `g_cluster`: Butina clustering on Tanimoto distance of Morgan vectors, threshold 0.6.
- `g_lock`: union of `g_fp` and `g_cluster` ONLY (via union-find; `g_scaffold` is NOT part of `g_lock`). `g_scaffold` is used only for the `cv_scaffold` scheme.

**Locked test set**: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` on `g_lock` with label as y; fold 0 is the locked test set (target ~20 %). It is touched once, at final evaluation. The locked set is drawn from all 784 labeled drugs, including `is_new_v2` drugs; the temporal experiment is separate and never shares a model with the locked evaluation.

**Dev set**: all labeled drugs not in the locked test set. Cross-validation on dev, for each seed in {42, 43, 44, 45, 46}:

- `cv_random`: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)` with groups `g_fp`.
- `cv_scaffold`: same with groups `g_scaffold`. Because a single scaffold can be large, the five largest scaffold groups and all fold sizes for each seed are reported in `review8_cv_scaffold.csv`.
- `cv_cluster`: same with groups `g_cluster`.

**Temporal experiment**: `temporal_test` = labeled drugs with `is_new_v2 True`; `temporal_train` = labeled drugs with `is_new_v2 False`. `cv_temporal`: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)` over `temporal_train` using groups `g_lock` (union of `g_fp` and `g_cluster`), for each seed. Hyperparameters for the temporal experiment are chosen only from these folds.

**Splits are frozen**: `data/processed/splits.csv` is written once; its SHA-256 is stored in `data/processed/splits_manifest.csv`; the script refuses to overwrite an existing `splits.csv`. Any change requires approval and a DECISIONS.md entry.

**Stop rules** (checked in `src/08_splits.py`; the script exits with an error if any triggers):

- Any `g_lock` component larger than 63 drugs (8 % of 784).
- Any Butina cluster larger than 78 drugs (10 % of 784).
- Locked set outside 150-165 drugs, or outside a 61-68 % positive rate.
- Any dev fold with fewer than 25 negative or 50 positive drugs.


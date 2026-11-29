# Decisions Log

*Record every change to labels, splits or metrics here, with the date and the reason.*

- **2026-11-01**: Python 3.12 used instead of 3.11 because 3.11 is not installed on this machine; all required libraries support 3.12.
- **2026-11-01**: Defined temporal holdout using drugs with Comment == "New" (added in DILIrank 2.0; 300 total, 169 labeled: 49 positive, 120 negative). To be evaluated once at the end as a separate experiment by retraining on the 813 older labeled drugs (519 positive, 294 negative).
- **2026-11-01**: Pre-registered scope rule defining domain as therapeutic small organic molecules (MW <= 1000 Da after parent extraction). Excluded based on chemical nature regardless of DILI label: proteins, antibodies, biologic-scale peptides, oligonucleotides, polymers/resins/mixtures/complexes/kits/nanoparticles, diagnostic radiotracers (primary analysis), and inorganic compounds with no carbon. Reason: structure review revealed that PubChem not_found entries (109 drugs) are overwhelmingly biologics, oligonucleotides, and macromolecular mixtures; 84 resolved drugs have MW > 1000 Da (mostly peptides/macromolecules); and 20 radiotracers are diagnostic agents rather than therapeutic small molecules. Seven target drugs must remain retained.
- **2026-11-01**: Resolution and scoping rules established:
  - Multi-match rule: each multi-match drug manually reviewed and assigned an explicit CID override based on exact title match, anhydrous form, or primary active stereoisomer recorded in `aliases.csv`.
  - Ivermectin: represented by its primary active component 22,23-dihydroavermectin B1a (CID 6321424, constituting >= 90% of the natural mixture).
  - Drug-carrier complexes: mapped to the active pharmaceutical moiety (e.g. Tetracycline phosphate complex -> Tetracycline CID 54675776; Phentermine resin complex -> Phentermine CID 4771); clinical DILI label inherited from the listed formulation.
  - Metal complexes and inorganics: excluded as a chemistry class regardless of DILI label (27 drugs sit in that category; 8 further metal-containing drugs were assigned to diagnostic_radiotracer by precedence). Organic drugs where metals serve solely as simple salt counterions (Na, K, Ca, Mg, Li) are retained in scope.
  - Deutetrabenazine: kept in scope (therapeutic deuterated small organic molecule, not a diagnostic radiotracer).
  - 1000 Da parent-weight rule: will be applied mechanically in Step 5 with no exceptions (including natural products like temsirolimus and fidaxomicin).
  - Epoetin alfa and Interferon alfa-2b: excluded as macromolecule_biologic_polymer after safety-net review (PubChem returned non-representative model records for these biologics).
  - Verteporfin: categorized as mixture_no_single_structure (regioisomeric benzoporphyrin mixture without a single molecular structure).
  - Colistimethate sodium and Urofollitropin (macromolecule_biologic_polymer) and Estrogens, conjugated (mixture_no_single_structure): excluded after safety-net review because the 1000 Da rule cannot catch biologics for which PubChem returns a partial record, so weight alone is not a safe screen. Estrogens, conjugated is a multi-component mixture where PubChem returned a single component.
- **2026-11-01**: Scope refinements and Step 5 parent extraction rules:
  - Peptides of 5 or more residues (e.g. Eptifibatide, Pentagastrin) are excluded even below 1000 Da as macromolecule_biologic_polymer, while short peptides (4 residues or fewer) and peptidomimetic protease inhibitors remain in scope.
  - Inorganic salts without C-H or C-C bonds (Sodium bicarbonate, Lanthanum carbonate) are excluded under inorganic_or_metal_complex.
  - Perflutren: excluded under mixture_no_single_structure (microsphere formulation; lipid-encapsulated perflutren gas).
  - Dextromethorphan polistirex: mapped by alias to its active moiety dextromethorphan (CID 5360696, formula C18H25NO).
  - Diagnostic dyes and contrast agents (16 drugs) are retained in the dataset but flagged with diagnostic_agent = True for a sensitivity analysis.
  - Step 5 rules: parent extraction uses the largest organic fragment; any drug whose two largest fragments are within a factor of 1.5 in heavy atoms must be flagged for manual review (e.g. pyrvinium pamoate); duplicate structures are collapsed by connectivity.
- **2026-11-01**: Step 6 decisions (Cutoffs and duplicate collapse):
  - Tautomer choice: Canonical tautomer `parent_smiles_taut` adopted as the standard canonical parent SMILES.
  - Molecular weight cutoff: 1000 Da cutoff applied mechanically; 55 heavy parents (> 1000 Da) removed and recorded in `review6_heavy_dropped.csv`.
  - Conflict duplicate group: `Amphetamine sulfate` (label = 1) and `Dextroamphetamine sulfate` (label = 0) share connectivity key `KWTSXDURSIMDCE`; retained both rows with their own labels as separate entries in train/test splits.
  - Mixed labeled/ambiguous duplicate groups (6 groups): retained both rows unchanged without relabeling or dropping.
  - Same-label duplicate groups (18 groups): collapsed each group into one representative row, recording all member drug names in `collapsed_from`; removed non-representatives saved to `review6_collapsed.csv`.
  - Small parents (Calcium acetate, Guanidine hydrochloride): retained in-scope.
  - Final dataset size in `parents_final.csv`: exactly 1,094 rows (787 labeled: 511 positive, 276 negative; 307 ambiguous; positive rate 64.9%).

- **2026-11-30**: Step 6 correction (supersedes the 2026-11-01 Step 6 decisions, which are retained above for the record):
  - Label-conflict duplicate group: Amphetamine sulfate (label 1) and Dextroamphetamine sulfate (label 0) share connectivity key `KWTSXDURSIMDCE`. **Both dropped** (previously both were retained) and saved to `data/processed/review6_label_conflicts.csv`. Reason: training and testing on the same parent structure with opposite labels leaks and distorts evaluation.
  - Representative rule for collapsing same-label duplicate groups (18 groups): (1) prefer is_new_v2 False, (2) shorter drug_name, (3) lowest ltkb_id. If ANY member of a group has is_new_v2 False, the kept row's is_new_v2 is set to False. Groups where is_new_v2 differed among members are recorded in `review6b_new_old_mixed_groups.csv`.
  - `tiny_parent` boolean column added (parent with <= 5 heavy atoms: Calcium acetate, Hydroxyurea, Acetohydroxamic acid, Guanidine hydrochloride). Rows are kept, not dropped.
  - The single `parent_smiles` column and `use_taut_smiles` column removed from `parents_final.csv`; both `parent_smiles_notaut` and `parent_smiles_taut` are retained.
  - **Tautomer choice is PENDING the user's decision.** A read-only diagnostic (306 of 1,092 parents differ between notaut and taut; 93 rows change connectivity key; 5 rows show carbonyl-to-imidic/oxime/enol shifts; 2 pairs change duplicate grouping) was saved as `review6b_tautomer_*.csv` files. The stored `connectivity_key` currently matches the taut-derived key.
  - Final dataset: 1,092 rows (785 labeled: 510 positive, 275 negative; 307 ambiguous; positive rate 64.97 %). 55 dropped for parent_mw > 1000, 2 dropped as label conflicts, 18 collapsed as duplicates.

- **2026-11-30 (tautomer decision)**: Tautomer canonicalization is NOT used for modelling. `smiles_model` is set to `parent_smiles_notaut`; `connectivity_key` is derived from `parent_smiles_notaut`. Reason: tautomer canonicalization changed 306 of 1,092 parents (28%), including chemically unusual forms — hydroxamic acids rewritten as imidic acids (e.g. Hydroxyurea, Acetohydroxamic acid, Vorinostat, Belinostat, Panobinostat lactate), steroid enones with the conjugated double bond relocated (e.g. Norethindrone acetate, Levonorgestrel), dihydropyridines rewritten as imines (e.g. Nicardipine, Nifedipine), and removal of stereochemistry from some parents (e.g. Melphalan, Methotrexate sodium). Additionally, 93 of 1,092 connectivity keys differed between the two versions, and 2 duplicate pairs changed their key string (though not their membership). `parent_smiles_taut` is retained in `parents_final.csv` as a reference column only.

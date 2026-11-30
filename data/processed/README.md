# data/processed - file inventory

Every file here and the script that generates it.
Files marked "provenance unknown" were created outside the scripted pipeline.

`src/verify_state.py` prints the project's expected counts and key drug checks against the
live data files; run it at any time to confirm the pipeline state matches `src/expected_counts.py`.

| File | Generating script |
|------|-------------------|
| `.gitkeep` | (placeholder, not generated) |
| `labels.csv` | `src/01_labels.py` |
| `name_review.csv` | `src/02_name_review.py` |
| `structures_raw.csv` | `src/03_fetch_structures.py` |
| `pubchem_failures.csv` | `src/03_fetch_structures.py` |
| `review_multimatch.csv` | `src/03_fetch_structures.py` |
| `review_not_found.csv` | `src/03_fetch_structures.py` |
| `review_random20.csv` | `src/03_fetch_structures.py` |
| `inscope_names.txt` | `src/03d_resolve_and_scope.py` |
| `structures_resolved.csv` | `src/03d_resolve_and_scope.py` |
| `scope_exclusions.csv` | `src/03d_resolve_and_scope.py` |
| `aliases.csv` | `src/03d_resolve_and_scope.py` |
| `ambiguous_drugs.csv` | `src/03d_resolve_and_scope.py` |
| `review_biologics.csv` | provenance unknown: created outside the scripted pipeline |
| `review_digits.csv` | provenance unknown: created outside the scripted pipeline |
| `review_fixable_candidates.csv` | `src/03b_review_structures.py` |
| `review_heavy.csv` | `src/03b_review_structures.py` |
| `review_heavy_non_peptide.csv` | `src/03b_review_structures.py` |
| `review_metal_counterions.csv` | `src/03b_review_structures.py` |
| `review_metals_and_inorganics.csv` | `src/03b_review_structures.py` |
| `review_multimatch_candidates.csv` | `src/03b_review_structures.py` |
| `review_radiotracers.csv` | `src/03b_review_structures.py` |
| `review_salt_stripped_four.csv` | `src/03b_review_structures.py` |
| `review_target_drugs.csv` | `src/03b_review_structures.py` |
| `review_title_mismatch.csv` | `src/03b_review_structures.py` |
| `review_title_mismatch_full.csv` | `src/03b_review_structures.py` |
| `parent_overrides.csv` | `src/03c_resolution_review.py` |
| `review5_dry_run_funnel.csv` | `src/05_standardize.py` |
| `review5_duplicate_groups.csv` | `src/05_standardize.py` |
| `review5_fragment_flag.csv` | `src/05_standardize.py` |
| `review5_heavy_parents.csv` | `src/05_standardize.py` |
| `review5_parent_mw_900_1000.csv` | `src/05_standardize.py` |
| `review5_parse_failures.csv` | provenance unknown: created outside the scripted pipeline |
| `review5_spot_checks.csv` | `src/05_standardize.py` |
| `review5_unusual_parents.csv` | provenance unknown: created outside the scripted pipeline |
| `review5b_parent_changes.csv` | `src/05_standardize.py` |
| `parents_candidate.csv` | `src/05_standardize.py` |
| `review6_heavy_dropped.csv` | `src/06_apply_cutoffs.py` |
| `review6_label_conflicts.csv` | `src/06_apply_cutoffs.py` |
| `review6_collapsed.csv` | `src/06_apply_cutoffs.py` |
| `review6b_new_old_mixed_groups.csv` | `src/06_apply_cutoffs.py` |
| `review6b_tautomer_connectivity.csv` | `src/06b_tautomer_diagnostic.py` |
| `review6b_tautomer_examples.csv` | `src/06b_tautomer_diagnostic.py` |
| `review6b_tautomer_imidic.csv` | `src/06b_tautomer_diagnostic.py` |
| `review6b_tautomer_spotcheck.csv` | `src/06b_tautomer_diagnostic.py` |
| `review6c_dup_groups_notaut_vs_taut.csv` | `src/06b_tautomer_diagnostic.py` only -- `src/06_apply_cutoffs.py` prints the comparison but does not write this file |
| `parents_final.csv` | `src/06_apply_cutoffs.py` |
| `features_morgan.csv` | `src/07_features.py` |
| `features_maccs.csv` | `src/07_features.py` |
| `features_descriptors.csv` | `src/07_features.py` |
| `features_manifest.csv` | `src/07_features.py` |
| `review7_rowcounts.csv` | `src/07_features.py` |
| `review7_morgan.csv` | `src/07_features.py` |
| `review7_descriptors.csv` | `src/07_features.py` |
| `review7_identical_fp.csv` | `src/07_features.py` |
| `review7_spotcheck.csv` | `src/07_features.py` |
| `review7b_small_heavy_atoms.csv` | `src/07b_scan_final.py` |
| `review7b_polymer_keywords.csv` | `src/07b_scan_final.py` |
| `review7b_identical_morgan_all.csv` | `src/07b_scan_final.py` |
| `review7d_multi_fragment.csv` | `src/07d_counterion_scan.py` |
| `review7d_counterion_parents.csv` | `src/07d_counterion_scan.py` |
| `review7d_parent_overrides.csv` | `src/07d_counterion_scan.py` |
| `review7e_repeated_fragments.csv` | `src/07e_counterion_scan.py` |
| `review7e_chosen_is_counterion.csv` | `src/07e_counterion_scan.py` |
| `review7e_multi_fragment_sorted.csv` | `src/07e_counterion_scan.py` |
| `review7e_simple_organics.csv` | `src/07e_counterion_scan.py` |

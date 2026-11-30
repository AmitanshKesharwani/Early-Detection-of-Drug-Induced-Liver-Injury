import pandas as pd, hashlib, pathlib, sys

P = pathlib.Path("data/processed")

def show(title): print("\n=== " + title + " ===")

f = pd.read_csv(P / "parents_final.csv")

c = pd.read_csv(P / "parents_candidate.csv")

s = pd.read_csv(P / "scope_exclusions.csv")

r = pd.read_csv(P / "structures_resolved.csv")

show("COUNTS (expected: exclusions 171, candidate 1165, final 1090, labeled 784 = 509 pos + 275 neg, ambiguous 306)")

print("python:", sys.version.split()[0])

print("scope_exclusions rows:", len(s))

print("candidate rows:", len(c))

print("final rows:", len(f))

lab = f[f["label"].notna()]

print("labeled:", len(lab), "pos:", int((lab["label"] == 1).sum()), "neg:", int((lab["label"] == 0).sum()), "ambiguous:", int(f["label"].isna().sum()))

new = lab[lab["is_new_v2"].astype(str).str.lower() == "true"]

print("new labeled pos/neg (expected 45/78):", int((new["label"] == 1).sum()), int((new["label"] == 0).sum()))

show("RAW FILE HASH (expected 97ed88a1...fbbfffc)")

print(hashlib.sha256(open(P / "structures_raw.csv", "rb").read()).hexdigest())

show("DRUG CHECKS: final file")

cols = [x for x in ["drug_name", "label", "parent_formula", "heavy_atoms", "parent_override_applied", "smiles_model"] if x in f.columns]

for n in ["Cysteamine bitartrate", "Fosfomycin tromethamine", "Methenamine hippurate", "Pyrantel pamoate", "Capreomycin sulfate", "Colestipol hydrochloride", "Vitamin E", "Isoniazid", "Methotrexate sodium", "Valproic acid"]:

    rows = f[f["drug_name"] == n]

    if len(rows) == 0:

        print(n, "-> NOT IN FINAL")

    else:

        print(rows[cols].to_string(index=False, header=False))

show("DRUG CHECKS: candidate file (override flags)")

ccols = [x for x in ["drug_name", "label", "parent_formula", "parent_override_applied", "frag1_heavy_atoms", "frag2_heavy_atoms", "n_fragments_before"] if x in c.columns]

for n in ["Cysteamine bitartrate", "Fosfomycin tromethamine", "Methenamine hippurate", "Pyrantel pamoate", "Capreomycin sulfate", "Vitamin E"]:

    rows = c[c["drug_name"] == n]

    print(n, "-> NOT IN CANDIDATE" if len(rows) == 0 else "")

    if len(rows): print(rows[ccols].to_string(index=False, header=False))

show("EXCLUSIONS CONTAIN")

for n in ["Capreomycin sulfate", "Colestipol hydrochloride"]:

    print(n, "->", bool((s["drug_name"] == n).any()))

show("VITAMIN E in structures_resolved.csv")

v = r[r["drug_name"] == "Vitamin E"]

print(v.T.to_string() if len(v) else "NOT FOUND")

show("PARENT OVERRIDES FILE")

print(open(P / "parent_overrides.csv", encoding="utf-8").read())

show("AGENTS.md: occurrences of the rule 'Never use PowerShell Get-Content'")

print(open("AGENTS.md", encoding="utf-8").read().count("Never use PowerShell Get-Content"))

show("DONE")

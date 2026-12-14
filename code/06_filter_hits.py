"""06 · Reproduce the paper's hit-filtering pipeline.

Port of `notebooks/Filtering hits and computing rationale scaffolds.ipynb`:

    hits.csv (3,646)
        -> PAINS / Brenk substructure alerts removed
        -> max Tanimoto < 0.5 against the 512 training actives
        -> beta-lactam / quinolone MCS filter removed

The paper reports 3,646 -> 1,261 -> 186.  This script prints every intermediate
count so the mapping between the published numbers and the notebook stages is
explicit rather than assumed.

Outputs results/filter_counts.json and results/remaining_after_filters.csv.
"""

import json
import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdFMCS
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

RDLogger.DisableLog("rdApp.*")


def load_hits() -> pd.DataFrame:
    hits = pd.read_csv(config.HITS_CSV, encoding="utf-8-sig")
    hits.columns = [c.strip() for c in hits.columns]
    hits = hits.dropna(subset=["SMILES"])
    hits["mol"] = hits["SMILES"].map(Chem.MolFromSmiles)
    return hits.dropna(subset=["mol"]).reset_index(drop=True)


def training_actives():
    train = pd.read_csv(config.TRAIN_CSV, encoding="utf-8-sig")
    actives = train[train["ACTIVITY"] == 1]["SMILES"]
    fps = []
    for smi in actives:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            fps.append(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048))
    return fps


def main() -> None:
    hits = load_hits()
    counts = {"hits_csv_rows": int(len(hits))}
    print(f"1. parsed hits: {len(hits)}")

    params = FilterCatalogParams()
    params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS)
    params.AddCatalog(FilterCatalogParams.FilterCatalogs.BRENK)
    catalog = FilterCatalog(params)

    keep_pains = []
    for mol in hits["mol"]:
        if catalog.GetFirstMatch(mol) is None:
            keep_pains.append(mol)
    counts["after_pains_brenk"] = len(keep_pains)
    print(f"2. after PAINS/Brenk: {len(keep_pains)} "
          f"(removed {len(hits) - len(keep_pains)})")

    actives = training_actives()
    counts["training_actives_used"] = len(actives)

    keep_tani = []
    for i, mol in enumerate(keep_pains):
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
        max_sim = 0.0
        for ref in actives:
            sim = DataStructs.FingerprintSimilarity(fp, ref)
            if sim > max_sim:
                max_sim = sim
        if max_sim < 0.5:
            keep_tani.append(mol)
        if (i + 1) % 200 == 0:
            print(f"   tanimoto {i + 1}/{len(keep_pains)} ...", flush=True)
    counts["after_tanimoto_lt_0_5"] = len(keep_tani)
    print(f"3. after Tanimoto<0.5: {len(keep_tani)} "
          f"(removed {len(keep_pains) - len(keep_tani)})")

    bl = Chem.MolFromSmiles("C1CNC1=O")
    fl = Chem.MolFromSmiles("C1=CC=C2C(=C1)C(=O)C=CN2")
    keep_final = []
    n_bl = n_fl = 0
    for i, mol in enumerate(keep_tani):
        mcs = rdFMCS.FindMCS([bl, mol], timeout=1,
                             bondCompare=rdFMCS.BondCompare.CompareOrderExact,
                             completeRingsOnly=True)
        patt = Chem.MolFromSmarts(mcs.smartsString)
        if patt is not None and patt.GetNumAtoms() >= 4:
            n_bl += 1
            continue
        mcs = rdFMCS.FindMCS([fl, mol], timeout=1,
                             bondCompare=rdFMCS.BondCompare.CompareOrderExact,
                             completeRingsOnly=True)
        patt = Chem.MolFromSmarts(mcs.smartsString)
        if patt is not None and patt.GetNumAtoms() >= 11:
            n_fl += 1
            continue
        keep_final.append(mol)
        if (i + 1) % 200 == 0:
            print(f"   MCS {i + 1}/{len(keep_tani)} ...", flush=True)

    counts["after_beta_lactam"] = n_bl
    counts["after_quinolone"] = n_fl
    counts["after_beta_lactam_quinolone"] = len(keep_final)
    print(f"4. after beta-lactam/quinolone MCS: {len(keep_final)} "
          f"(beta-lactam {n_bl}, quinolone {n_fl})")

    counts["reference_sequence"] = list(config.REF_FILTER_COUNTS)
    counts["rationales_csv_rows"] = int(len(pd.read_csv(config.RATIONALES_CSV, encoding="utf-8-sig")))
    (config.RESULTS / "filter_counts.json").write_text(
        json.dumps(counts, indent=2), encoding="utf-8"
    )
    pd.DataFrame({"SMILES": [Chem.MolToSmiles(m) for m in keep_final]}).to_csv(
        config.RESULTS / "remaining_after_filters.csv", index=False
    )
    print(f"\nwrote {config.RESULTS / 'filter_counts.json'}")
    print(f"reference (paper): {config.REF_FILTER_COUNTS}, "
          f"rationales.csv rows: {counts['rationales_csv_rows']}")


if __name__ == "__main__":
    main()

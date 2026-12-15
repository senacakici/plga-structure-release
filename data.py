"""Loading, cleaning and formulation-level tables for the PLGA microparticle dataset.

One row of the raw file is one (formulation, time) release measurement. Every column except
Time and Release is constant within a formulation, which is checked on load. Units follow the
dataset paper (Bao et al. 2025, Table 2): polymer molecular weight in kDa, particle size in µm,
drug loading and encapsulation efficiency in %, solubility-enhancer concentration in %,
time in days and release as a fraction of the drug load.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAW_FILE = Path(__file__).resolve().parents[2] / "data" / "raw" / "mp_dataset_initial.xlsx"

RENAME = {
    "Formulation Index": "fid",
    "Drug SMILES": "smiles",
    "Polymer Mw": "Mw",
    "Polymer Mn": "Mn",
    "Polymer Molecular Weight (unit not specified)": "MW_unspecified",
    "LA/GA": "LA_GA",
    "Formulation Method": "method",
    "Initial Drug-to-Polymer Ratio": "DP_ratio",
    "Particle Size": "size_um",
    "Drug Loading Capacity": "DLC_pct",
    "Drug Encapsulation Efficiency": "EE_pct",
    "Solubility Enhancer Concentration": "SE_pct",
    "Time": "t_day",
    "Release": "F",
    "Drug": "drug",
}
STATIC = ["drug", "smiles", "Mw", "Mn", "MW_unspecified", "PDI", "LA_GA", "method", "DP_ratio",
          "size_um", "DLC_pct", "EE_pct", "SE_pct", "DOI"]


def load_long(path=RAW_FILE) -> pd.DataFrame:
    """Raw release table, one row per measurement, sorted by formulation and time."""
    df = pd.read_excel(path).rename(columns=RENAME)
    df["drug"] = df["drug"].str.strip()
    df["DOI"] = df["DOI"].str.strip()
    varying = df.groupby("fid")[STATIC].nunique(dropna=False).gt(1).sum()
    if varying.any():
        raise ValueError(f"static columns vary within a formulation: {varying[varying > 0].to_dict()}")
    return df.sort_values(["fid", "t_day"]).reset_index(drop=True)


def polymer_mw(form: pd.DataFrame) -> pd.DataFrame:
    """One molecular-weight value per formulation, with the type that was reported.

    Priority Mw > Mn > unspecified, as in the dataset paper's processed file. The type is kept
    because Mw and Mn of the same polymer differ by the dispersity (typically 1.5-2).
    """
    mw = form["Mw"].copy()
    kind = pd.Series(np.where(form["Mw"].notna(), "Mw", None), index=form.index, dtype=object)
    use_mn = mw.isna() & form["Mn"].notna()
    mw[use_mn], kind[use_mn] = form.loc[use_mn, "Mn"], "Mn"
    use_un = mw.isna() & form["MW_unspecified"].notna()
    mw[use_un], kind[use_un] = form.loc[use_un, "MW_unspecified"], "unspecified"
    return pd.DataFrame({"polymer_MW_kDa": mw, "MW_type": kind})


def drug_descriptors(smiles: pd.Series) -> pd.DataFrame:
    """RDKit descriptors computed from the SMILES strings (stereochemistry is not encoded)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")
    rows = {}
    for s in smiles.unique():
        m = Chem.MolFromSmiles(s)
        rows[s] = (dict(drug_MW=np.nan, drug_logP=np.nan, drug_TPSA=np.nan, drug_HBD=np.nan, drug_HBA=np.nan,
                        smiles_ok=False) if m is None else
                   dict(drug_MW=Descriptors.MolWt(m), drug_logP=Crippen.MolLogP(m),
                        drug_TPSA=rdMolDescriptors.CalcTPSA(m), drug_HBD=Lipinski.NumHDonors(m),
                        drug_HBA=Lipinski.NumHAcceptors(m), smiles_ok=True))
    return pd.DataFrame([rows[s] for s in smiles], index=smiles.index)


def curve_qc(long: pd.DataFrame) -> pd.DataFrame:
    """Per-curve sampling and quality statistics."""
    def one(s):
        t, f = s["t_day"].to_numpy(), s["F"].to_numpy()
        df_ = np.diff(f)
        return pd.Series({
            "n_points": len(t), "t_last_day": t.max(), "F_max": f.max(), "F_last": f[-1],
            "n_duplicate_times": int(len(t) - len(np.unique(t))),
            "n_decreases": int((df_ < -1e-9).sum()),
            "largest_decrease": float(max(0.0, -df_.min())) if len(df_) else 0.0,
            "n_above_1": int((f > 1).sum()),
        })
    return long.groupby("fid").apply(one)


def formulations(long: pd.DataFrame) -> pd.DataFrame:
    """One row per formulation: recorded features, derived features and curve QC."""
    form = long.groupby("fid")[STATIC].first()
    form = form.join(polymer_mw(form)).join(drug_descriptors(form["smiles"]))
    form["n_formulations_in_DOI"] = form.groupby("DOI")["drug"].transform("size")
    return form.join(curve_qc(long))

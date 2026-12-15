"""Feature matrices for the cross-study models.

Skewed positive variables enter on a log10 scale (polymer molecular weight, drug:polymer ratio,
particle size, drug molecular weight); the solubility-enhancer concentration as log10(1 + %).
The single S/W/O/W formulation is grouped with W/O/W. Tree models are unaffected by these
monotone transforms; linear models are not, which is why they are applied to all models alike.
"""
import numpy as np
import pandas as pd

DESIGN = ["log_polymer_MW", "MW_is_Mn", "MW_is_unspecified", "LA_GA", "method_SOW", "method_WOW",
          "log_DP_ratio", "log1p_SE"]
CHARACTERISATION = ["log_size", "DLC_pct", "EE_pct"]
DRUG = ["log_drug_MW", "drug_logP", "drug_TPSA", "drug_HBD", "drug_HBA"]

FEATURE_SETS = {
    "design": DESIGN,
    "design+drug": DESIGN + DRUG,
    "design+char": DESIGN + CHARACTERISATION,
    "design+char+drug": DESIGN + CHARACTERISATION + DRUG,
}
# columns that must be permuted together in importance analysis
BLOCKS = {"MW type": ["MW_is_Mn", "MW_is_unspecified"], "method": ["method_SOW", "method_WOW"]}

LABELS = {
    "log_polymer_MW": "polymer MW", "MW type": "MW type reported", "LA_GA": "LA:GA ratio", "method": "emulsion method",
    "log_DP_ratio": "drug:polymer ratio", "log1p_SE": "solubility enhancer", "log_size": "particle size",
    "DLC_pct": "drug loading", "EE_pct": "encapsulation eff.", "log_drug_MW": "drug MW", "drug_logP": "drug logP",
    "drug_TPSA": "drug TPSA", "drug_HBD": "drug H-bond donors", "drug_HBA": "drug H-bond acceptors",
}


def build(form: pd.DataFrame) -> pd.DataFrame:
    m = form["method"].replace({"S/W/O/W": "W/O/W"})
    X = pd.DataFrame(index=form.index)
    X["log_polymer_MW"] = np.log10(form["polymer_MW_kDa"])
    X["MW_is_Mn"] = (form["MW_type"] == "Mn").astype(float)
    X["MW_is_unspecified"] = (form["MW_type"] == "unspecified").astype(float)
    X["LA_GA"] = form["LA_GA"]
    X["method_SOW"] = (m == "S/O/W").astype(float)
    X["method_WOW"] = (m == "W/O/W").astype(float)
    X["log_DP_ratio"] = np.log10(form["DP_ratio"])
    X["log1p_SE"] = np.log10(1 + form["SE_pct"])
    X["log_size"] = np.log10(form["size_um"])
    X["DLC_pct"] = form["DLC_pct"]
    X["EE_pct"] = form["EE_pct"]
    X["log_drug_MW"] = np.log10(form["drug_MW"])
    for c in ["drug_logP", "drug_TPSA", "drug_HBD", "drug_HBA"]:
        X[c] = form[c].astype(float)
    if X.isna().any().any():
        raise ValueError(f"missing feature values: {X.isna().sum()[lambda s: s > 0].to_dict()}")
    return X

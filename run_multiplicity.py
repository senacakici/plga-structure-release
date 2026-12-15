"""Multiple-comparison control: Holm and Benjamini-Hochberg adjustment within each family of tests.

    python run_multiplicity.py

Reads data/results/ (run run_within.py and run_crossstudy.py first) and writes
data/results/multiplicity_tests.csv. Takes a second.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from plga_release import multiplicity as M


def main():
    res = ROOT / "data" / "results"
    t = M.family_tables(res)
    t.to_csv(res / "multiplicity_tests.csv", index=False)
    for fam, g in t.groupby("family", sort=False):
        print(f"{fam}: {len(g)} tests, {int((g['p'] < 0.05).sum())} with p < 0.05, "
              f"{int((g['p_holm'] < 0.05).sum())} after Holm, {int((g['q_bh'] < 0.05).sum())} with BH q < 0.05")


if __name__ == "__main__":
    main()

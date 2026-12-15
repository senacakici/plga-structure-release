"""Research question 3: reproduce the reported targets of Sharma et al. (2026) with time in days and in hours.

    python run_unitcheck.py

Writes data/results/unitcheck_*.csv (seconds).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from plga_release import data as D, unitcheck as U


def main():
    out = ROOT / "data" / "results"
    out.mkdir(parents=True, exist_ok=True)
    long = D.load_long()
    table, variants, per = U.comparison(long)
    table.T.to_csv(out / "unitcheck_reported_vs_recomputed.csv")
    variants.to_csv(out / "unitcheck_interpolation_variants.csv", index=False)
    per.to_csv(out / "unitcheck_per_formulation.csv")
    U.burst_classes(long).to_csv(out / "unitcheck_burst_classes.csv", index=False)
    print(table.T.to_string())
    print(variants.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

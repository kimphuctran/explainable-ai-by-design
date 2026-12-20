"""Regenerate the eight study figures from saved CSV files without model fitting.

Notebook outputs are intentionally left unchanged. Execute a notebook to refresh
its displayed images after changing its underlying study results.
"""
from pathlib import Path

import pandas as pd

from comparative_benchmark import make_plots as real_plots
from geometric_study import make_plots as geometric_plots
from shape_study import make_plots as shape_plots
from application_study import make_plots as application_plots

HERE = Path(__file__).resolve().parent


def main():
    root = HERE.parent / "results"
    real = root / "real"
    real_plots(real, pd.read_csv(real / "outer_folds.csv"),
               pd.read_csv(real / "local_fidelity.csv"),
               pd.read_csv(real / "refit_fold_summary.csv").to_dict("records"))
    shape_plots(root / "shape", pd.read_csv(root / "shape/first_effect_curves.csv"))
    geometry = root / "geometry"
    geometric_plots(geometry, pd.read_csv(geometry / "model_summary.csv"),
                    pd.read_csv(geometry / "extension_audit.csv"),
                    pd.read_csv(geometry / "coordinate_audit.csv"))
    application = root / "application"
    application_plots(application, pd.read_csv(application / "model_summary.csv"),
                      pd.read_csv(application / "case_summary.csv"))
    print("Eight study figures regenerated from saved numbers; no models refitted.")


if __name__ == "__main__":
    main()

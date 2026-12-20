"""Arithmetic checks on released measurements, without causal interpretations."""
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def steel_algebraic_audit():
    path = HERE/"data/steel_plates/Faults.NNA"
    text = [line.split() for line in path.read_text().splitlines() if line.strip()]
    a = np.asarray(text, float)
    names = (HERE/"data/steel_plates/Faults27x7_var").read_text().splitlines()
    x = {name: a[:, j] for j, name in enumerate(names[:27])}
    dx = x["X_Maximum"]-x["X_Minimum"]
    dy = x["Y_Maximum"]-x["Y_Minimum"]
    with np.errstate(divide="ignore", invalid="ignore"):
        candidates = [
            ("LogOfAreas", "log10(Pixels_Areas)", np.log10(x["Pixels_Areas"])),
            ("Log_X_Index", "log10(X_Perimeter)", np.log10(x["X_Perimeter"])),
            ("Log_Y_Index", "log10(Y_Perimeter)", np.log10(x["Y_Perimeter"])),
            ("Log_X_Index", "log10(X_Maximum-X_Minimum)", np.log10(dx)),
            ("Log_Y_Index", "log10(Y_Maximum-Y_Minimum)", np.log10(dy)),
            ("Outside_X_Index", "(X_Maximum-X_Minimum)/Length_of_Conveyer", dx/x["Length_of_Conveyer"]),
            ("Edges_X_Index", "(X_Maximum-X_Minimum)/X_Perimeter", dx/x["X_Perimeter"]),
            ("Edges_Y_Index", "(Y_Maximum-Y_Minimum)/Y_Perimeter", dy/x["Y_Perimeter"]),
            ("Square_Index", "min(dx,dy)/max(dx,dy)", np.minimum(dx, dy)/np.maximum(dx, dy)),
            ("Orientation_Index", "(dy-dx)/max(dx,dy)", (dy-dx)/np.maximum(dx, dy)),
            ("Empty_Index", "1-Pixels_Areas/(dx*dy)", 1-x["Pixels_Areas"]/(dx*dy)),
            ("Outside_Global_Index", "(sign(dy-dx)+1)/2", (np.sign(dy-dx)+1)/2)]
    rows = []
    for column, formula, expected in candidates:
        j = names.index(column)
        tolerance = np.asarray([float(Decimal("0.5")*(Decimal(10)**Decimal(row[j]).as_tuple().exponent))
                                for row in text])
        finite = np.isfinite(expected)
        error = np.abs(x[column][finite]-expected[finite])
        rows.append({"column": column, "candidate_formula": formula, "checked_rows": int(finite.sum()),
                     "uncheckable_rows": int((~finite).sum()), "maximum_absolute_error": float(error.max()),
                     "root_mean_squared_error": float(np.sqrt(np.mean(error**2))),
                     "rows_matching_recorded_precision": int(np.sum(error <= tolerance[finite]+1e-12)),
                     "rounding_rule": "half of the last recorded decimal unit, plus 1e-12 numerical tolerance"})
    rows.append({"column": "TypeOfSteel_A300 + TypeOfSteel_A400",
                 "candidate_formula": "1, with each entry in {0,1}", "checked_rows": len(a),
                 "uncheckable_rows": 0,
                 "maximum_absolute_error": float(np.max(np.abs(x["TypeOfSteel_A300"]+x["TypeOfSteel_A400"]-1))),
                 "root_mean_squared_error": 0.,
                 "rows_matching_recorded_precision": int(np.sum((x["TypeOfSteel_A300"]+x["TypeOfSteel_A400"] == 1)
                     & np.isin(x["TypeOfSteel_A300"], [0, 1]) & np.isin(x["TypeOfSteel_A400"], [0, 1]))),
                 "rounding_rule": "exact binary arithmetic"})
    return pd.DataFrame(rows)


def query_relation_residuals(data, values):
    """Mean absolute residuals on a query array; scales remain relation-specific."""
    x = {name: values[:, j] for j, name in enumerate(data["features"])}
    if data["name"] == "steel":
        checks = {
            "binary_material_complement": x["TypeOfSteel_A300"]+x["TypeOfSteel_A400"]-1,
            "log_area_relation": x["LogOfAreas"]-np.log10(x["Pixels_Areas"]),
            "outside_x_relation": x["Outside_X_Index"]-(x["X_Maximum"]-x["X_Minimum"])/x["Length_of_Conveyer"],
            "coordinate_ordering_violation": ((x["X_Maximum"]<=x["X_Minimum"]) |
                                                (x["Y_Maximum"]<=x["Y_Minimum"])).astype(float)}
    else:
        checks = {"recorded_HOMA_scaled_product": x["HOMA"]-.0555*x["Glucose"]*x["Insulin"]/22.5}
    return [{"relation": name, "mean_absolute_residual": float(np.mean(np.abs(error))),
             "maximum_absolute_residual": float(np.max(np.abs(error)))} for name, error in checks.items()]


if __name__ == "__main__":
    print(steel_algebraic_audit().to_string(index=False))

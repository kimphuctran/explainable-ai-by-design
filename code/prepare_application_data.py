"""Prepare attributed CSV examples and explicit domain schemas for csv_workflow."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def prepare(output_dir=None):
    output = Path(output_dir or HERE/"examples")
    output.mkdir(parents=True, exist_ok=True)
    matrix = np.loadtxt(HERE/"data/steel_plates/Faults.NNA")
    names = (HERE/"data/steel_plates/Faults27x7_var").read_text().splitlines()
    steel = pd.DataFrame(matrix[:, :27], columns=names[:27])
    assert ((steel.TypeOfSteel_A300+steel.TypeOfSteel_A400) == 1).all()
    assert set(steel.TypeOfSteel_A300.unique()) == {0., 1.}
    steel["steel_grade"] = np.where(steel.TypeOfSteel_A300 == 1, "A300", "A400")
    steel = steel.drop(columns=["TypeOfSteel_A300", "TypeOfSteel_A400"])
    steel.insert(0, "record_id", [f"steel_{i:04d}" for i in range(len(steel))])
    steel["fault_type"] = matrix[:, 27:].argmax(1)
    steel.to_csv(output/"steel.csv", index=False)
    steel_schema = {
        "schema_version": 1, "name": "steel_fault_type",
        "description": "Seven recorded fault types. The two complementary material indicators are represented by one categorical column. No fault-free class.",
        "row_id": "record_id",
        "target": {"name": "fault_type", "labels": [str(i) for i in range(7)],
                   "class_names": {str(i): name for i, name in enumerate(names[27:])}},
        "features": [{"name": name, "type": "categorical" if name == "steel_grade" else "numeric",
                      "unit": "category" if name == "steel_grade" else "recorded UCI units; physical unit not specified"}
                     for name in steel.columns if name not in ("record_id", "fault_type")],
        "split": {"strategy": "stratified", "test_fraction": .2, "seed": 42},
        "model": {"basis": "spline", "ridge": .001, "smooth": .01, "group": 0.},
        "explanation": {"class": "2", "reference": "6"}}
    coimbra = pd.read_csv(HERE/"data/coimbra/dataR2.csv")
    coimbra.insert(0, "record_id", [f"coimbra_{i:03d}" for i in range(len(coimbra))])
    coimbra.to_csv(output/"coimbra.csv", index=False)
    # Units follow Table 1 of the primary paper, doi:10.1186/s12885-017-3877-1.
    # Its adiponectin unit agrees with UCI's attribute description, while the
    # UCI variable-table unit differs. The numerical source values are unchanged.
    units = {"Age": "year", "BMI": "kg/m^2", "Glucose": "mg/dL", "Insulin": "microU/mL",
             "HOMA": "recorded index", "Leptin": "ng/mL", "Adiponectin": "microg/mL",
             "Resistin": "ng/mL", "MCP.1": "pg/dL"}
    coimbra_schema = {
        "schema_version": 1, "name": "coimbra_case_control",
        "description": "Released case-control status. Units follow the primary paper's Table 1; input numbers are not converted. Probabilities are not prospective population risk.",
        "row_id": "record_id",
        "target": {"name": "Classification", "labels": ["1", "2"],
                   "class_names": {"1": "healthy_control", "2": "patient"}},
        "features": [{"name": name, "type": "numeric", "unit": unit} for name, unit in units.items()],
        "split": {"strategy": "stratified", "test_fraction": .2, "seed": 42},
        "model": {"basis": "spline", "ridge": .001, "smooth": .01, "group": 0.},
        "explanation": {"class": "2", "reference": "1"}}
    for name, schema in (("steel", steel_schema), ("coimbra", coimbra_schema)):
        (output/f"{name}.schema.json").write_text(json.dumps(schema, indent=2)+"\n")
    return output


if __name__ == "__main__":
    print(prepare())

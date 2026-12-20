"""Fit and explain an additive classifier from a CSV table and a domain schema.

Numeric and categorical value terms are separate from missingness terms.
Only training rows determine bases, categories, centering, and coefficients.
The saved model is a versioned JSON document containing numeric arrays and
metadata; loading does not deserialize Python objects.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.interpolate import BSpline
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import SplineTransformer
from threadpoolctl import threadpool_limits

from design_models import StructuredLogit, probability_metrics, versions, write_json

FORMAT = "native-additive-json/v1"


def validate_schema(schema):
    """Validate the supported subset of domain.schema.json without extra packages."""
    if schema.get("schema_version") != 1:
        raise ValueError("schema_version must equal 1.")
    if not isinstance(schema.get("name"), str) or not schema["name"]:
        raise ValueError("A nonempty schema name is required.")
    target = schema.get("target", {})
    if set(target).difference({"name", "labels", "class_names"}):
        raise ValueError("Unsupported target-schema key.")
    allowed = {"schema_version", "name", "description", "row_id", "target", "features", "split", "model", "explanation"}
    if set(schema).difference(allowed):
        raise ValueError(f"Unsupported schema keys: {sorted(set(schema).difference(allowed))}")
    labels = target.get("labels", [])
    if not target.get("name") or len(labels) < 2 or any(not isinstance(x, str) for x in labels):
        raise ValueError("target needs a column name and at least two string labels.")
    if len(set(labels)) != len(labels):
        raise ValueError("Target labels must be unique and ordered.")
    features = schema.get("features", [])
    names = [x.get("name") for x in features]
    if not features or len(set(names)) != len(names) or any(not x for x in names):
        raise ValueError("Feature names must be nonempty and unique.")
    for spec in features:
        if set(spec).difference({"name", "type", "unit", "description"}):
            raise ValueError("Unsupported feature-schema key.")
        if spec.get("type") not in ("numeric", "categorical") or not spec.get("unit"):
            raise ValueError("Every feature needs type numeric/categorical and an explicit unit string.")
    split = schema.get("split", {})
    if set(split).difference({"strategy", "test_fraction", "seed", "group_column", "time_column", "gap_rows"}):
        raise ValueError("Unsupported split key; check group_column, time_column, and gap_rows.")
    for key in ("seed", "gap_rows"):
        if key in split:
            value = split[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not float(value).is_integer():
                raise ValueError(f"split.{key} must be an integer.")
    strategy = split.get("strategy")
    if strategy not in ("stratified", "group", "time"):
        raise ValueError("split.strategy must be stratified, group, or time.")
    if not 0 < float(split.get("test_fraction", .2)) < .5:
        raise ValueError("test_fraction must be between zero and one half.")
    metadata = [target["name"], schema.get("row_id")]
    if strategy == "group":
        if not split.get("group_column"):
            raise ValueError("A group split needs group_column.")
        metadata.append(split["group_column"])
    if strategy == "time":
        if not split.get("time_column") or int(split.get("gap_rows", 0)) < 0:
            raise ValueError("A time split needs time_column and nonnegative gap_rows.")
        metadata.append(split["time_column"])
    if set(names).intersection(x for x in metadata if x is not None):
        raise ValueError("Target, row identifier, and split metadata must not be model features.")
    model = schema.get("model", {})
    if set(model).difference({"basis", "ridge", "smooth", "group"}):
        raise ValueError("Unsupported model parameter; expected basis, ridge, smooth, or group.")
    if model.get("basis", "spline") not in ("linear", "spline"):
        raise ValueError("model.basis must be linear or spline.")
    for key, default in (("ridge", 1e-3), ("smooth", 1e-2), ("group", 0.)):
        value = float(model.get(key, default))
        if not np.isfinite(value) or value < 0 or (key == "ridge" and value == 0):
            raise ValueError("Penalties must be finite and nonnegative, with ridge strictly positive.")
    contrast = schema.get("explanation", {"class": labels[-1], "reference": labels[0]})
    if set(contrast).difference({"class", "reference"}):
        raise ValueError("Unsupported explanation key; expected class and reference.")
    if contrast.get("class") not in labels or contrast.get("reference") not in labels:
        raise ValueError("Explanation class and reference must be declared target labels.")
    if contrast["class"] == contrast["reference"]:
        raise ValueError("Explanation class and reference must differ.")
    return schema


def load_schema(path):
    return validate_schema(json.loads(Path(path).read_text()))


def read_table(path, schema, require_target=True):
    dtype = {f["name"]: "string" for f in schema["features"] if f["type"] == "categorical"}
    dtype[schema["target"]["name"]] = "string"
    if schema.get("row_id"):
        dtype[schema["row_id"]] = "string"
    frame = pd.read_csv(path, dtype=dtype)
    required = {f["name"] for f in schema["features"]}
    if require_target:
        required.add(schema["target"]["name"])
    absent = required.difference(frame.columns)
    if absent:
        raise ValueError(f"Missing required columns: {sorted(absent)}")
    for spec in schema["features"]:
        if spec["type"] == "numeric":
            values = pd.to_numeric(frame[spec["name"]], errors="raise")
            if np.isinf(values.to_numpy(float)).any():
                raise ValueError(f"Infinite numeric values in {spec['name']}.")
            frame[spec["name"]] = values
    key = schema.get("row_id")
    if key and (key not in frame or frame[key].isna().any() or frame[key].duplicated().any()):
        raise ValueError("The declared row_id must exist, be nonmissing, and be unique.")
    return frame


def encode_target(frame, schema):
    column = schema["target"]["name"]
    if column not in frame:
        return None
    if frame[column].isna().any():
        raise ValueError("Target labels must not be missing when the target column is present.")
    labels = schema["target"]["labels"]
    lookup = {value: i for i, value in enumerate(labels)}
    values = frame[column].astype(str)
    unknown = set(values).difference(lookup)
    if unknown:
        raise ValueError(f"Undeclared target labels: {sorted(unknown)}")
    return values.map(lookup).to_numpy(int)


def split_indices(frame, schema, y):
    """Return training, test, and excluded row positions for the declared split."""
    split = schema["split"]
    strategy, fraction = split["strategy"], float(split.get("test_fraction", .2))
    seed = int(split.get("seed", 42))
    index = np.arange(len(frame))
    excluded = np.array([], dtype=int)
    if strategy == "stratified":
        train, test = train_test_split(index, test_size=fraction, random_state=seed, stratify=y)
    elif strategy == "group":
        key = split["group_column"]
        if key not in frame or frame[key].isna().any() or frame[key].nunique() < 2:
            raise ValueError("A group split needs at least two nonmissing groups.")
        train, test = next(GroupShuffleSplit(n_splits=1, test_size=fraction,
                                             random_state=seed).split(frame, y, frame[key]))
        assert not set(frame.iloc[train][key]).intersection(frame.iloc[test][key])
    else:
        key = split["time_column"]
        if key not in frame:
            raise ValueError("The declared time column is absent.")
        stamp = pd.to_datetime(frame[key], utc=True, errors="raise")
        if stamp.isna().any():
            raise ValueError("Time values must not be missing.")
        ordered = np.argsort(stamp.to_numpy(), kind="stable")
        boundary = int(np.floor((1-fraction)*len(frame)))
        boundary = min(max(boundary, 1), len(frame)-1)
        cutoff = stamp.iloc[ordered[boundary]]
        # A timestamp never appears on both sides of the split.
        test = np.flatnonzero((stamp >= cutoff).to_numpy())
        past = ordered[(stamp.iloc[ordered] < cutoff).to_numpy()]
        gap = int(split.get("gap_rows", 0))
        train = past[:-gap] if gap else past
        excluded = past[-gap:] if gap else excluded
        if not len(train) or not len(test):
            raise ValueError("The time boundary and gap leave an empty training or test partition.")
        assert stamp.iloc[train].max() < stamp.iloc[test].min()
    if set(np.unique(y[train])) != set(range(len(schema["target"]["labels"]))):
        raise ValueError("Every declared target class must occur in the training partition.")
    assert not set(train).intersection(test)
    return np.sort(train), np.sort(test), np.sort(excluded)


class SchemaFeatureMap:
    """Observed-value blocks and distinct centered missingness-indicator blocks.

    A value block is (1-m_j) times its observed-training-centered basis.
    Its missingness block is m_j minus the training missing fraction.
    Categories are learned from training only; unseen prediction categories
    are rejected rather than silently assigned a fitted effect.
    """
    def __init__(self, features, kind="spline"):
        self.features, self.kind = features, kind

    @staticmethod
    def _values(frame, state):
        s = frame[state["name"]]
        missing = s.isna().to_numpy()
        if state["type"] == "numeric":
            numeric = pd.to_numeric(s, errors="raise").to_numpy(float)
            if np.isinf(numeric).any():
                raise ValueError(f"Infinite numeric values in {state['name']}.")
            z = (np.where(missing, state["location"], numeric)-state["location"])/state["scale"]
            if state["basis"] == "linear":
                raw = z[:, None]
            else:
                lower, upper = state["domain"]
                raw = BSpline(state["knots"], np.eye(state["q"]), state["degree"],
                              extrapolate=False)(np.clip(z, lower, upper))
        else:
            text = s.astype("string")
            values = text.fillna("").to_numpy(str)
            unknown = set(values[~missing]).difference(state["categories"])
            if unknown:
                raise ValueError(f"Unseen categories in {state['name']}: {sorted(unknown)}")
            raw = (values[:, None] == np.asarray(state["categories"])[None, :]).astype(float)
        value = (raw-np.asarray(state["basis_mean"]))*(~missing)[:, None]
        indicator = missing.astype(float)[:, None]-state["missing_fraction"]
        return value, indicator

    def fit(self, frame):
        self.n_fit_, self.d_ = len(frame), len(self.features)
        self.states_, self.slices_, self.terms_, blocks, penalties = [], [], [], [], []
        start = 0
        for spec in self.features:
            name, kind = spec["name"], spec["type"]
            s = frame[name]
            missing = s.isna().to_numpy()
            if missing.all():
                raise ValueError(f"Feature {name} has no observed training values.")
            state = {"name": name, "type": kind, "unit": spec["unit"],
                     "missing_fraction": float(missing.mean()),
                     "observed_training_rows": int((~missing).sum())}
            if kind == "numeric":
                observed = pd.to_numeric(s[~missing], errors="raise").to_numpy(float)
                if not np.isfinite(observed).all():
                    raise ValueError(f"Nonfinite observed values in {name}.")
                location, scale = float(observed.mean()), float(observed.std())
                scale = scale if scale > 1e-12 else 1.
                z = (observed-location)/scale
                state.update(location=location, scale=scale,
                             minimum=float(observed.min()), maximum=float(observed.max()))
                if self.kind == "linear" or len(np.unique(z)) <= 3:
                    state.update(basis="linear", q=1)
                    raw = z[:, None]
                    penalty = np.zeros((1, 1))
                else:
                    knots = np.unique(np.quantile(z, np.linspace(0, 1, 5)))
                    tr = SplineTransformer(knots=knots[:, None], degree=3,
                                           include_bias=True, extrapolation="constant")
                    raw = tr.fit_transform(z[:, None])
                    spline = tr.bsplines_[0]
                    state.update(basis="spline", degree=3, knots=spline.t.tolist(),
                                 domain=[float(knots[0]), float(knots[-1])], q=raw.shape[1])
                    second = np.diff(np.eye(raw.shape[1]), n=2, axis=0)
                    penalty = second.T@second
            else:
                categories = sorted(s[~missing].astype(str).unique().tolist())
                state.update(basis="one_hot", categories=categories, q=len(categories))
                raw = (s[~missing].astype(str).to_numpy()[:, None] == np.asarray(categories)[None, :]).astype(float)
                penalty = np.zeros((len(categories), len(categories)))
            state["basis_mean"] = raw.mean(axis=0).tolist()
            value, indicator = self._values(frame, state)
            for block, role, block_penalty in ((value, "value", penalty),
                                                (indicator, "missingness", np.zeros((1, 1)))):
                width = block.shape[1]
                self.slices_.append(slice(start, start+width))
                self.terms_.append({"name": name+":"+role, "feature": name, "kind": role,
                                    "input_unit": spec["unit"]})
                blocks.append(block)
                penalties.append(block_penalty)
                start += width
            self.states_.append(state)
        self.p_ = start
        self.penalty_ = np.zeros((start, start))
        for sl, block in zip(self.slices_, penalties):
            self.penalty_[sl, sl] = block
        self.training_design_ = np.column_stack(blocks)
        return self

    def transform(self, frame):
        return np.column_stack([block for state in self.states_ for block in self._values(frame, state)])

    def state(self):
        return {"features": self.features, "kind": self.kind, "n_fit": self.n_fit_,
                "states": self.states_, "terms": self.terms_, "p": self.p_}

    @classmethod
    def from_state(cls, value):
        obj = cls(value["features"], value["kind"])
        obj.n_fit_, obj.d_ = int(value["n_fit"]), len(value["features"])
        obj.states_, obj.terms_, obj.p_ = value["states"], value["terms"], int(value["p"])
        obj.slices_, start = [], 0
        for state in obj.states_:
            if state["type"] == "numeric" and not float(state["scale"]) > 0:
                raise ValueError("Invalid scale in model bundle.")
            if not 0 <= float(state["missing_fraction"]) <= 1:
                raise ValueError("Invalid missing fraction in model bundle.")
            q = int(state["q"])
            if q < 1 or len(state["basis_mean"]) != q:
                raise ValueError("Invalid basis dimensions in model bundle.")
            for width in (q, 1):
                obj.slices_.append(slice(start, start+width))
                start += width
        if start != obj.p_ or len(obj.terms_) != len(obj.slices_):
            raise ValueError("Inconsistent term dimensions in model bundle.")
        return obj


def fit_frame(frame, schema, y=None):
    """Fit on exactly the supplied rows, with fixed schema-declared penalties."""
    validate_schema(schema)
    y = encode_target(frame, schema) if y is None else np.asarray(y, int)
    if y is None or set(np.unique(y)) != set(range(len(schema["target"]["labels"]))):
        raise ValueError("Every declared target class must occur in the supplied training rows.")
    settings = schema.get("model", {})
    mapping = SchemaFeatureMap(schema["features"], settings.get("basis", "spline"))
    model = StructuredLogit(ridge=float(settings.get("ridge", 1e-3)),
                            smooth=float(settings.get("smooth", 1e-2)),
                            group=float(settings.get("group", 0.)), feature_map=mapping)
    with threadpool_limits(limits=1):
        model.fit(frame, y)
    if not model.fit_info_["converged"]:
        raise RuntimeError("The additive fit did not satisfy its convergence criterion; inspect settings and data.")
    model.domain_schema_ = schema
    return model


def save_bundle(model, path):
    write_json(path, {"format": FORMAT, "schema": model.domain_schema_,
        "feature_map": model.map_.state(), "classes": model.classes_,
        "intercept": model.intercept_, "coefficients": model.coef_,
        "fit_diagnostics": model.fit_info_, "versions": versions()})


def load_bundle(path):
    """Read a trusted local numeric JSON bundle; no Python object loading occurs."""
    value = json.loads(Path(path).read_text())
    if value.get("format") != FORMAT:
        raise ValueError("Unsupported model-bundle format.")
    schema = validate_schema(value["schema"])
    model = StructuredLogit()
    model.domain_schema_ = schema
    model.map_ = SchemaFeatureMap.from_state(value["feature_map"])
    model.classes_ = np.asarray(value["classes"], int)
    model.K_ = len(schema["target"]["labels"])
    model.intercept_ = np.asarray(value["intercept"], float)
    model.coef_ = np.asarray(value["coefficients"], float)
    model.fit_info_ = value["fit_diagnostics"]
    if (model.coef_.shape != (model.map_.p_, model.K_) or
            model.intercept_.shape != (model.K_,) or
            not np.array_equal(model.classes_, np.arange(model.K_)) or
            not np.isfinite(model.coef_).all() or not np.isfinite(model.intercept_).all()):
        raise ValueError("Invalid coefficient arrays in model bundle.")
    return model


def _metrics(y, probability):
    if y is None:
        return {"status": "not_evaluated", "reason": "Target column not supplied."}
    from sklearn.metrics import roc_auc_score
    classes = probability.shape[1]
    count = np.bincount(y, minlength=classes)
    prediction = probability.argmax(1)
    recall = [float(np.mean(prediction[y == k] == k)) if count[k] else None for k in range(classes)]
    q = np.maximum(probability, 1e-12); q /= q.sum(axis=1, keepdims=True)
    report = {"status": "evaluated" if (count > 0).all() else "partial", "rows": len(y),
              "class_denominators": count.tolist(), "per_class_recall": recall,
              "accuracy": float(np.mean(prediction == y)),
              "balanced_accuracy": float(np.mean(recall)) if (count > 0).all() else None,
              "log_loss": float(-np.log(q[np.arange(len(y)), y]).mean()),
              "brier_sum": float(np.mean(np.sum((probability-np.eye(classes)[y])**2, axis=1))),
              "zero_true_class_probabilities": int(np.sum(probability[np.arange(len(y)), y] == 0)),
              "probability_clip_for_log_loss": 1e-12}
    if classes == 2:
        report.update(sensitivity=recall[1], specificity=recall[0],
                      roc_auc=float(roc_auc_score(y, probability[:, 1])) if (count > 0).all() else None)
    if not (count > 0).all():
        report["reason"] = "An absent class leaves its recall, full-class balanced accuracy, and binary AUC unidentified."
    return report


def write_predictions(model, frame, output_dir, row_positions=None):
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    schema = model.domain_schema_
    labels = schema["target"]["labels"]
    contrast = schema.get("explanation", {"class": labels[-1], "reference": labels[0]})
    k, r = labels.index(contrast["class"]), labels.index(contrast["reference"])
    score, probability, terms = model.scores(frame), model.predict_proba(frame), model.components(frame)
    residual = float(np.max(np.abs(score-model.intercept_-terms.sum(axis=1))))
    if residual > 1e-9:
        raise ArithmeticError("Native score reconstruction exceeded tolerance.")
    row_positions = np.arange(len(frame)) if row_positions is None else np.asarray(row_positions)
    row_ids = frame[schema["row_id"]].astype(str).to_numpy() if schema.get("row_id") else row_positions.astype(str)
    y = encode_target(frame, schema)
    pred = {"row_id": row_ids, "source_row": row_positions,
            "predicted_label": np.asarray(labels)[probability.argmax(1)],
            "contrast_class": contrast["class"], "contrast_reference": contrast["reference"],
            "score_contrast": score[:, k]-score[:, r]}
    if y is not None:
        pred["recorded_label"] = np.asarray(labels)[y]
    for j in range(len(labels)):
        pred[f"probability_class_{j}"] = probability[:, j]
        pred[f"score_class_{j}"] = score[:, j]
    pd.DataFrame(pred).to_csv(output/"predictions.csv", index=False)
    components = []
    for i, row_id in enumerate(row_ids):
        components.append({"row_id": row_id, "term": "intercept", "feature": "", "kind": "intercept",
                           "input_unit": "", "input_missing": False,
                           "contribution": float(model.intercept_[k]-model.intercept_[r])})
        for j, metadata in enumerate(model.map_.terms_):
            components.append({"row_id": row_id, "term": metadata["name"],
                "feature": metadata["feature"], "kind": metadata["kind"],
                "input_unit": metadata["input_unit"],
                "input_missing": bool(pd.isna(frame.iloc[i][metadata["feature"]])),
                "contribution": float(terms[i, j, k]-terms[i, j, r])})
    pd.DataFrame(components).to_csv(output/"native_components.csv", index=False)
    quality = []
    for state in model.map_.states_:
        s = frame[state["name"]]
        outside = ((s < state["minimum"]) | (s > state["maximum"])).sum() if state["type"] == "numeric" else 0
        quality.append({"feature": state["name"], "type": state["type"], "unit": state["unit"],
                        "training_observed_rows": state["observed_training_rows"],
                        "training_missing_fraction": state["missing_fraction"],
                        "prediction_rows": len(frame), "prediction_missing_rows": int(s.isna().sum()),
                        "missing_state_unseen_in_training": bool(s.isna().any() and state["missing_fraction"] == 0),
                        "outside_observed_numeric_range": int(outside)})
    pd.DataFrame(quality).to_csv(output/"feature_report.csv", index=False)
    metrics = _metrics(y, probability)
    metrics["class_order"] = labels
    if len(labels) == 2:
        metrics["positive_label"] = labels[1]
    write_json(output/"metrics.json", metrics)
    audit = {"rows": len(frame), "training_rows": model.map_.n_fit_,
             "maximum_score_reconstruction_residual": residual,
             "contrast": contrast, "contribution_scale": "log score contrast, not probability",
             "reference": "Value bases centered on observed training values; missingness indicators centered on training fractions.",
             "missing_value_policy": "Zero observed-value block plus a separate missingness block; no median value is displayed as observed.",
             "unseen_category_policy": "reject",
             "missing_states_not_observed_during_training": [x["feature"] for x in quality if x["missing_state_unseen_in_training"]],
             "fit_diagnostics": model.fit_info_, "versions": versions()}
    write_json(output/"audit.json", audit)
    return {"metrics": metrics, "audit": audit}


def fit_csv(data_path, schema_path, output_dir):
    """Split, fit on training rows, and write held-out predictions and accounting."""
    start = perf_counter()
    schema = load_schema(schema_path)
    frame = read_table(data_path, schema)
    y = encode_target(frame, schema)
    train, test, excluded = split_indices(frame, schema, y)
    model = fit_frame(frame.iloc[train], schema, y[train])
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    save_bundle(model, output/"model.json")
    write_json(output/"domain.json", schema)
    partitions = np.full(len(frame), "excluded", dtype=object)
    partitions[train], partitions[test] = "train", "test"
    membership = pd.DataFrame({"source_row": np.arange(len(frame)), "partition": partitions})
    if schema.get("row_id"):
        membership["row_id"] = frame[schema["row_id"]].astype(str)
    membership.to_csv(output/"split_membership.csv", index=False)
    report = write_predictions(model, frame.iloc[test], output, test)
    report["audit"].update(split=schema["split"], excluded_rows=len(excluded),
                           evaluation_partition="held-out test", elapsed_seconds=perf_counter()-start)
    write_json(output/"audit.json", report["audit"])
    return {"model": model, "train_indices": train, "test_indices": test, **report}


def predict_csv(data_path, bundle_path, output_dir):
    model = load_bundle(bundle_path)
    frame = read_table(data_path, model.domain_schema_, require_target=False)
    return write_predictions(model, frame, output_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("fit", "predict"):
        command = sub.add_parser(name)
        command.add_argument("--data", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--schema" if name == "fit" else "--bundle", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "fit":
        result = fit_csv(args.data, args.schema, args.output)
    else:
        result = predict_csv(args.data, args.bundle, args.output)
    print(json.dumps({key: result[key] for key in ("metrics", "audit")}, indent=2))


if __name__ == "__main__":
    main()

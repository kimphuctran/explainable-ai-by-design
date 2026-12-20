"""Verify saved studies and independently check the implemented numerical identities.

This module needs only the public code and numerical results. It does not read
manuscript, solution, or PDF files and does not repeat the full benchmark.
"""
from __future__ import annotations

from pathlib import Path
import json
import unittest
import io

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from design_models import StructuredLogit, IntegratedSplineLogit, write_json, versions
from comparative_benchmark import load_data, homa_audit, NATIVE_MODELS, REFIT_MODELS
from geometric_study import phi, tangent_geometry, nearest_coordinates, true_score, true_coordinate_gradient

HERE = Path(__file__).resolve().parent


def finite_difference_check(function, value, rng, samples=24):
    value = np.asarray(value, float).copy()
    _, gradient = function(value)
    gradient = np.asarray(gradient).reshape(value.shape)
    indices = rng.choice(value.size, size=min(samples, value.size), replace=False)
    error = []
    step = 1e-6
    for k in indices:
        plus, minus = value.copy(), value.copy()
        plus.flat[k] += step
        minus.flat[k] -= step
        numerical = (function(plus)[0] - function(minus)[0]) / (2 * step)
        error.append(abs(numerical - gradient.flat[k]))
    return max(error)


def verify_real_results(results_dir=None):
    """Recompute losses, split exclusions, and all stored refit dispersions."""
    output = Path(results_dir or HERE.parent / "results")
    real_dir = output / "real"
    report = json.loads((real_dir / "report.json").read_text())
    assert report["protocol"]["quick_pilot"] is False
    assert report["protocol"]["outer_folds"] == 5
    assert report["protocol"]["inner_folds"] == 3
    assert report["protocol"]["refit_sensitivity"]["bootstrap_repeats"] == 50
    membership = pd.read_csv(real_dir / "outer_membership.csv")
    inner = pd.read_csv(real_dir / "inner_membership.csv")
    predictions = pd.read_csv(real_dir / "heldout_predictions.csv")
    folds = pd.read_csv(real_dir / "outer_folds.csv")
    fits = pd.read_csv(real_dir / "solver_diagnostics.csv")
    refits = pd.read_csv(real_dir / "refit_diagnostics.csv")
    grids = report["protocol"]["model_grids"]
    expected_fits = 2 * 5 * (3 * sum(map(len, grids.values())) + len(grids))
    expected_native = 2 * 5 * (3 * sum(len(grids[k]) for k in NATIVE_MODELS) + len(NATIVE_MODELS))
    assert len(fits) == expected_fits == report["solver_fits"] == 1150
    assert fits.model.isin(NATIVE_MODELS).sum() == expected_native == 760
    assert len(refits) == report["bootstrap_fits"] == 1500
    assert report["nonconverged_fits"] == report["nonconverged_bootstrap_fits"] == 0
    assert fits.converged.all() and refits.converged.all()
    assert report["maximum_reconstruction_error"] < 1e-9
    maximum_metric_error = maximum_dispersion_error = 0.
    raw_component_values = 0
    for data in load_data():
        dataset, X, y = data["name"], data["X"], data["y"]
        provenance = next(item for item in report["datasets"] if item["name"] == dataset)
        assert provenance["source_sha256"] == data["source_sha256"]
        assert provenance["rows"] == len(y)
        test_members = membership[(membership.dataset == dataset) & (membership.partition == "test")]
        assert len(test_members) == len(X)
        assert test_members.row.value_counts().eq(1).all()
        for fold in range(5):
            heldout = set(test_members[test_members.outer_fold == fold].row)
            in_fold = membership[(membership.dataset == dataset) & (membership.outer_fold == fold)]
            training = set(in_fold[in_fold.partition == "train"].row)
            assert not heldout.intersection(training)
            assert training | heldout == set(range(len(X)))
            inner_fold = inner[(inner.dataset == dataset) & (inner.outer_fold == fold)]
            assert not heldout.intersection(inner_fold.row)
            assert set(inner_fold.row) <= training
        K = len(data["classes"])
        dataset_predictions = predictions[predictions.dataset == dataset]
        assert np.array_equal(dataset_predictions.true_class.to_numpy(int),
                              y[dataset_predictions.row.to_numpy(int)])
        assert len(dataset_predictions) == len(X) * len(grids)
        for (fold, name), block in dataset_predictions.groupby(["outer_fold", "model"]):
            p = block[[f"p{k}" for k in range(K)]].to_numpy()
            assert np.allclose(p.sum(1), 1., atol=1e-12) and (p >= 0).all()
            truth = block.true_class.to_numpy(int)
            q = np.maximum(p, 1e-12)
            q /= q.sum(1, keepdims=True)
            loss = -np.log(q[np.arange(len(truth)), truth]).mean()
            saved = folds[(folds.dataset == dataset) & (folds.outer_fold == fold) & (folds.model == name)]
            assert len(saved) == 1
            maximum_metric_error = max(maximum_metric_error, abs(loss - saved.log_loss.iloc[0]))
        values = pd.read_csv(real_dir / f"{dataset}_refit_terms.csv")
        groups = pd.read_csv(real_dir / f"{dataset}_correlation_groups.csv")
        saved_dispersion = pd.read_csv(real_dir / f"{dataset}_refit_summary.csv")
        assert len(saved_dispersion) == 5 * len(REFIT_MODELS)
        for (fold, name), block in values.groupby(["outer_fold", "model"]):
            block = block.sort_values(["refit", "anchor"])
            B, T = block.refit.nunique(), block.anchor.nunique()
            assert B == 50 and len(block) == B * T
            assert not block.duplicated(["refit", "anchor"]).any()
            terms = block[data["features"]].to_numpy().reshape(B, T, X.shape[1])
            raw_component_values += terms.size
            assert np.isfinite(terms).all()
            feature_index = {feature: j for j, feature in enumerate(data["features"])}
            group_indices = [[feature_index[f] for f in g.feature]
                             for _, g in groups[groups.outer_fold == fold].groupby("group")]
            assert sorted(j for g in group_indices for j in g) == list(range(X.shape[1]))
            grouped = np.stack([terms[:, :, g].sum(2) for g in group_indices], axis=2)
            individual_rms = np.sqrt(terms.var(0).sum(1).mean())
            grouped_rms = np.sqrt(grouped.var(0).sum(1).mean())
            saved = saved_dispersion[(saved_dispersion.outer_fold == fold) & (saved_dispersion.model == name)].iloc[0]
            maximum_dispersion_error = max(maximum_dispersion_error,
                abs(individual_rms - saved.individual_term_rms), abs(grouped_rms - saved.grouped_term_rms))
            assert saved.max_reconstruction_error < 1e-9
    assert maximum_metric_error < 1e-10
    assert maximum_dispersion_error < 1e-10
    assert raw_component_values == 764100
    local = pd.read_csv(real_dir / "local_fidelity.csv")
    assert len(local) == 2 * 5 * 16 * 5 * 7 * 2 * 2 * 2
    assert set(local.target_scale) == {"score_contrast", "probability_contrast"}
    assert set(local.outer_fold) == set(range(5))
    assert np.isfinite(local[["weighted_rmse", "anchor_error"]].to_numpy()).all()
    assert (local[["weighted_rmse", "anchor_error"]] >= 0).all().all()
    clipping = pd.read_csv(real_dir / "clipping_sensitivity.csv")
    assert set(clipping.clip_level) == {1e-2, 1e-4, 1e-6, 1e-12}
    assert set(clipping.model) == {"tree", "forest"}
    coimbra = next(data for data in load_data() if data["name"] == "coimbra")
    assert coimbra["X"].shape == (116, 9)
    assert np.array_equal(np.bincount(coimbra["y"]), [52, 64])
    assert coimbra["contrast"] == (1, 0)
    _, homa = homa_audit(HERE / "data/coimbra/dataR2.csv")
    assert homa["scaled_product_rows_agreeing_at_recorded_precision"] == 116
    assert homa["over_405_rows_agreeing_at_recorded_precision"] == 2
    return {"passed": True, "selection_and_final_fits": expected_fits,
            "native_selection_and_final_fits": expected_native, "bootstrap_fits": len(refits),
            "raw_bootstrap_component_values_recomputed": raw_component_values,
            "local_audit_records": len(local), "clipping_audit_records": len(clipping),
            "saved_prediction_log_loss_max_discrepancy": maximum_metric_error,
            "saved_refit_dispersion_max_discrepancy": maximum_dispersion_error,
            "coimbra_original_class_counts": {"healthy_control": 52, "patient": 64},
            "coimbra_homa_arithmetic_check": homa}


def verify_application_results(results_dir=None):
    """Check saved plain-JSON bundles, exported terms, and corruption records."""
    from csv_workflow import load_bundle, read_table
    output = Path(results_dir or HERE.parent / "results") / "application"
    report = json.loads((output / "report.json").read_text())
    metrics = pd.read_csv(output / "fold_metrics.csv")
    assert len(metrics) == report["evaluation_records"] == 180
    assert report["fits"] == 20 and report["all_fits_converged"]
    assert report["maximum_reconstruction_residual"] < 1e-9
    maximum_export = maximum_reload = 0.
    for name in ("steel", "coimbra"):
        location = output / name
        model = load_bundle(location / "model.json")
        frame = read_table(location / "corrupted_test.csv", model.domain_schema_)
        predictions = pd.read_csv(location / "predictions.csv")
        components = pd.read_csv(location / "native_components.csv")
        summed = components.groupby("row_id").contribution.sum()
        joined = predictions.set_index("row_id").join(summed.rename("reconstructed"), validate="one_to_one")
        assert joined.reconstructed.notna().all()
        maximum_export = max(maximum_export, float(np.max(np.abs(joined.score_contrast - joined.reconstructed))))
        missing = components[(components.kind == "value") & components.input_missing]
        assert len(missing) > 0 and (missing.contribution == 0).all()
        scores = model.scores(frame)
        saved = predictions[[f"score_class_{k}" for k in range(scores.shape[1])]].to_numpy()
        maximum_reload = max(maximum_reload, float(np.max(np.abs(scores - saved))))
        assert np.allclose(model.predict_proba(frame),
                           predictions[[f"probability_class_{k}" for k in range(scores.shape[1])]], atol=1e-12)
    assert maximum_export < 1e-9 and maximum_reload < 1e-12
    suite = unittest.defaultTestLoader.loadTestsFromName("test_csv_workflow")
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=0).run(suite)
    assert result.wasSuccessful(), stream.getvalue()
    return {"passed": True, "application_fits": 20, "condition_records": 180,
            "exported_contrast_max_residual": maximum_export,
            "json_scores_vs_exported_csv_max_difference": maximum_reload,
            "csv_workflow_tests_run": result.testsRun}


def run(results_dir=None):
    output = Path(results_dir or HERE.parent / "results")
    rng = np.random.default_rng(744)
    with threadpool_limits(limits=1):
        X = rng.normal(size=(90, 4)); y = np.arange(90) % 3
        model = StructuredLogit(smooth=.01).fit(X, y)
        A = rng.normal(0, .3, size=(model.coef_.shape[0] + 1, 3))
        multinomial_error = finite_difference_check(model._objective_gradient, A, rng)
        pair = StructuredLogit(smooth=.01, interactions=((0, 1), (2, 3))).fit(X, y)
        pair_A = rng.normal(0, .3, size=(pair.coef_.shape[0] + 1, 3))
        pair_error = finite_difference_check(pair._objective_gradient, pair_A, rng)
        xs = rng.uniform(-1, 1, size=(80, 3)); ys = np.arange(80) % 2
        shape = IntegratedSplineLogit([1, -1, 0]).fit(xs, ys)
        v = rng.normal(0, .3, size=1 + shape.coef_.size)
        binary_error = finite_difference_check(shape._objective_gradient, v, rng)
        assert max(multinomial_error, pair_error, binary_error) < 1e-7
        U = rng.uniform(-.7, .7, size=(80, 2))
        J, G, _ = tangent_geometry(U)
        expected = np.linalg.solve(G, np.swapaxes(J, 1, 2))
        derivative = []
        h = 1e-6
        xp = phi(U)
        for j in range(3):
            delta = np.zeros(3); delta[j] = h
            derivative.append((nearest_coordinates(xp + delta) - nearest_coordinates(xp - delta)) / (2 * h))
        observed = np.stack(derivative, axis=2)
        projection_error = float(np.max(np.abs(expected - observed)))
        numeric = []
        for j in range(2):
            delta = np.zeros(2); delta[j] = h
            numeric.append((true_score(U + delta) - true_score(U - delta)) / (2 * h))
        truth_error = float(np.max(np.abs(np.column_stack(numeric) - true_coordinate_gradient(U))))
        assert max(projection_error, truth_error) < 1e-7
        real = verify_real_results(output)
        application = verify_application_results(output)
    shape_report = json.loads((output / "shape/report.json").read_text())
    assert shape_report["maximum_constrained_grid_violation"] < 1e-10
    assert shape_report["maximum_reconstruction_error"] < 1e-9
    report = {"passed": True, "versions": versions(),
              "multinomial_objective_gradient_max_error": multinomial_error,
              "pairwise_objective_gradient_max_error": pair_error,
              "binary_shape_objective_gradient_max_error": binary_error,
              "nearest_projection_jacobian_max_error": projection_error,
              "truth_gradient_max_error": truth_error,
              "real": real, "application": application,
              "scope": "Numerical identities, saved-record consistency, declared split exclusions, and CSV interface behavior; no manuscript files required."}
    write_json(output / "verification.json", report)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run()

"""Controlled recorded-column corruption with a reusable native CSV model.

Both source datasets are complete. Missing entries and measurement perturbations
below are generated explicitly for this study. They are not observed collection
failures, physical interventions, or evidence of clinical benefit.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from csv_workflow import (encode_target, fit_frame, load_bundle, load_schema,
                          read_table, save_bundle, write_predictions)
from design_models import probability_metrics, versions, write_json
from prepare_application_data import prepare

HERE = Path(__file__).resolve().parent
MASK_RATES = (0., .1, .3)
NOISE_LEVELS = (0., .05, .15)
TRAIN_MASK_RATES = (0., .15)


def corrupt(frame, features, uniforms, normal, mask_rate, noise_level, scales):
    result = frame.copy()
    for j, spec in enumerate(features):
        name = spec["name"]
        if spec["type"] == "numeric":
            result[name] = result[name].to_numpy(float)+noise_level*scales[name]*normal[:, j]
        result.loc[result.index[uniforms[:, j] < mask_rate], name] = np.nan
    return result


def make_plots(output, summary, cases):
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    colors = ["#17365d", "#237a57", "#a83f3c"]
    fig, axes = plt.subplots(2, 1, figsize=(4.8, 4.8), layout="constrained")
    for ax, dataset, title in zip(axes, ("steel", "coimbra"), ("Steel", "Coimbra")):
        subset = summary[(summary.dataset == dataset) & (summary.training_mask_rate == .15)]
        for color, level in zip(colors, NOISE_LEVELS):
            part = subset[subset.noise_sd_fraction == level].sort_values("test_mask_rate")
            ax.errorbar(100*part.test_mask_rate, part.log_loss_mean, yerr=part.log_loss_sd,
                        color=color, marker="o", capsize=3, label=f"Noise SD = {level:g} training SD")
        ax.set_title(title+"; training mask rate 15%")
        ax.set_xlabel("Test missingness rate (%)")
        ax.set_ylabel("Held-out log loss")
        ax.set_xticks([0, 10, 30])
    axes[0].legend(frameon=False, fontsize=8.5)
    fig.savefig(output/"application_corruption.pdf")
    fig.savefig(output/"application_corruption.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(4.8, 4.1), layout="constrained")
    for ax, dataset, title in zip(axes, ("steel", "coimbra"), ("Steel class contrast", "Coimbra patient/control contrast")):
        row = cases[cases.dataset == dataset].iloc[0]
        values = [row.intercept, row.value_term_sum, row.missingness_term_sum, row.score_contrast]
        ax.barh(["Intercept", "Value terms", "Missingness terms", "Total score"], values,
                color=[colors[0], colors[1], colors[2], "#72579a"])
        ax.axvline(0, color=".4", lw=.7)
        ax.invert_yaxis()
        ax.set_xlabel("Log score contrast")
        ax.set_title(title)
    fig.savefig(output/"application_accounting.pdf")
    fig.savefig(output/"application_accounting.png", dpi=180)
    plt.close(fig)


def run(output_dir=None):
    output = Path(output_dir or HERE.parent/"results/application")
    output.mkdir(parents=True, exist_ok=True)
    examples = prepare()
    metrics, predictions, membership, diagnostics, cases, measurements = [], [], [], [], [], []
    begin = perf_counter()
    maximum_residual = maximum_reload_difference = 0.
    with threadpool_limits(limits=1):
        for dataset_index, dataset in enumerate(("steel", "coimbra")):
            schema = load_schema(examples/f"{dataset}.schema.json")
            frame = read_table(examples/f"{dataset}.csv", schema)
            y = encode_target(frame, schema)
            features = schema["features"]
            labels = schema["target"]["labels"]
            k, r = labels.index(schema["explanation"]["class"]), labels.index(schema["explanation"]["reference"])
            splitter = StratifiedKFold(5, shuffle=True, random_state=20261220)
            for fold, (train, test) in enumerate(splitter.split(frame, y)):
                training, testing = frame.iloc[train].copy(), frame.iloc[test].copy()
                for partition, positions in (("train", train), ("test", test)):
                    membership.extend({"dataset": dataset, "outer_fold": fold, "source_row": int(i),
                                       "partition": partition} for i in positions)
                scales = {f["name"]: float(training[f["name"]].std(ddof=0)) for f in features if f["type"] == "numeric"}
                train_rng = np.random.default_rng(25000+100*dataset_index+fold)
                test_rng = np.random.default_rng(26000+100*dataset_index+fold)
                train_uniform = train_rng.random((len(train), len(features)))
                test_uniform = test_rng.random((len(test), len(features)))
                normal = test_rng.normal(size=test_uniform.shape)
                for training_rate in TRAIN_MASK_RATES:
                    incomplete = corrupt(training, features, train_uniform, np.zeros_like(train_uniform),
                                         training_rate, 0., scales)
                    model = fit_frame(incomplete, schema, y[train])
                    diagnostics.append({"dataset": dataset, "outer_fold": fold,
                                        "training_mask_rate": training_rate, **model.fit_info_})
                    for missing_rate in MASK_RATES:
                        for level in NOISE_LEVELS:
                            observed = corrupt(testing, features, test_uniform, normal, missing_rate, level, scales)
                            probability = model.predict_proba(observed)
                            terms = model.components(observed)
                            scores = model.scores(observed)
                            residual = float(np.max(np.abs(scores-model.intercept_-terms.sum(1))))
                            maximum_residual = max(maximum_residual, residual)
                            for j, spec in enumerate(features):
                                absent = observed[spec["name"]].isna().to_numpy()
                                assert np.all(terms[absent, 2*j] == 0)
                            record = {"dataset": dataset, "outer_fold": fold, "training_mask_rate": training_rate,
                                      "test_mask_rate": missing_rate, "noise_sd_fraction": level,
                                      "test_rows": len(test), "max_reconstruction_error": residual,
                                      **probability_metrics(y[test], probability)}
                            metrics.append(record)
                            for i, index in enumerate(test):
                                predictions.append({"dataset": dataset, "outer_fold": fold,
                                    "training_mask_rate": training_rate, "test_mask_rate": missing_rate,
                                    "noise_sd_fraction": level, "source_row": int(index),
                                    "true_class": int(y[index]),
                                    **{f"p{c}": float(p) for c, p in enumerate(probability[i])}})
                            if fold == 0 and training_rate == .15 and missing_rate == .3 and level == .15:
                                destination = output/dataset
                                destination.mkdir(exist_ok=True)
                                save_bundle(model, destination/"model.json")
                                observed.to_csv(destination/"corrupted_test.csv", index=False)
                                write_predictions(model, observed, destination, test)
                                reloaded = load_bundle(destination/"model.json")
                                difference = float(np.max(np.abs(reloaded.scores(observed)-scores)))
                                maximum_reload_difference = max(maximum_reload_difference, difference)
                                # The selection rule uses only the generated mask, not a prediction.
                                case_position = int(np.flatnonzero(observed[[f["name"] for f in features]].isna().any(axis=1))[0])
                                case_row = int(test[case_position])
                                value_sum = float((terms[case_position, ::2, k]-terms[case_position, ::2, r]).sum())
                                missing_sum = float((terms[case_position, 1::2, k]-terms[case_position, 1::2, r]).sum())
                                cases.append({"dataset": dataset, "source_row": case_row,
                                    "recorded_class": int(y[case_row]), "contrast_class": schema["explanation"]["class"],
                                    "contrast_reference": schema["explanation"]["reference"],
                                    "intercept": float(model.intercept_[k]-model.intercept_[r]),
                                    "value_term_sum": value_sum, "missingness_term_sum": missing_sum,
                                    "score_contrast": float(scores[case_position, k]-scores[case_position, r]),
                                    "missing_features": int(observed.iloc[case_position][[f["name"] for f in features]].isna().sum())})
                                for spec in features:
                                    name = spec["name"]
                                    measurements.append({"dataset": dataset, "source_row": case_row,
                                        "feature": name, "unit": spec["unit"], "original_value": testing.iloc[case_position][name],
                                        "provided_value": observed.iloc[case_position][name],
                                        "generated_missing": bool(pd.isna(observed.iloc[case_position][name]))})
                    print(f"{dataset} fold {fold}, training mask {training_rate:g}: fitted and evaluated nine corruptions.", flush=True)
    detail = pd.DataFrame(metrics)
    detail.to_csv(output/"fold_metrics.csv", index=False)
    pd.DataFrame(predictions).to_csv(output/"heldout_predictions.csv", index=False)
    pd.DataFrame(membership).to_csv(output/"split_membership.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(output/"fit_diagnostics.csv", index=False)
    cases = pd.DataFrame(cases); cases.to_csv(output/"case_summary.csv", index=False)
    pd.DataFrame(measurements).to_csv(output/"case_measurements.csv", index=False)
    summary = detail.groupby(["dataset", "training_mask_rate", "test_mask_rate", "noise_sd_fraction"]).agg(
        log_loss_mean=("log_loss", "mean"), log_loss_sd=("log_loss", "std"),
        accuracy_mean=("accuracy", "mean"), balanced_accuracy_mean=("balanced_accuracy", "mean"),
        brier_mean=("brier_sum", "mean")).reset_index()
    summary.to_csv(output/"model_summary.csv", index=False)
    make_plots(output, summary, cases)
    report = {"versions": versions(), "protocol": {
        "outer_folds": 5, "outer_seed": 20261220, "fixed_model": {"ridge": .001, "smooth": .01, "group": 0.},
        "training_mask_rates": TRAIN_MASK_RATES, "test_mask_rates": MASK_RATES, "noise_sd_fractions": NOISE_LEVELS,
        "train_mask_seed": "25000 + 100*dataset_index + fold", "test_draw_seed": "26000 + 100*dataset_index + fold",
        "dataset_order": ["steel", "coimbra"],
        "masking": "Independent uniforms per row and feature, including the categorical steel grade; nested masks reuse the same uniforms.",
        "noise": "Independent Gaussian perturbations of each numeric recorded column, SD equal to the specified fraction of complete outer-training SD; the same normal draws are reused across levels.",
        "order": "Add numeric error, then mask; targets and metadata are unchanged.",
        "dependence_limit": "Independent recorded-column errors can violate algebraic or physical relationships; this is a controlled stress test, not a model of real acquisition failures.",
        "selection": "Penalties fixed in advance. No application-study test outcomes select a setting.",
        "uncertainty": "Whiskers are sample SD across the five outer folds, not confidence intervals.",
        "case_rule": "First outer fold, 15% training masks, 30% test masks, 0.15-SD noise; first test row with at least one generated missing entry."},
        "fits": len(diagnostics), "evaluation_records": len(detail),
        "maximum_reconstruction_residual": maximum_residual,
        "maximum_json_reload_score_difference": maximum_reload_difference,
        "all_fits_converged": bool(all(x["converged"] for x in diagnostics)),
        "elapsed_seconds": perf_counter()-begin}
    assert maximum_residual < 1e-9 and maximum_reload_difference < 1e-12
    write_json(output/"report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    run(parser.parse_args().output)

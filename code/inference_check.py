"""Fixed-design Gaussian audit of contrast variance and regularization bias.

This is a synthetic statistical experiment, not an interval procedure for the
cross-validated real-data models.  The two-column design, penalty, contrasts,
noise scale, and roughness bound are fixed before any responses are generated.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
from scipy.stats import norm


def _normal_interval_probability(lower: float, upper: float) -> float:
    """Probability of a standard normal lying between two finite endpoints."""
    if lower >= 0.0:
        return float(norm.sf(lower) - norm.sf(upper))
    if upper <= 0.0:
        return float(norm.cdf(upper) - norm.cdf(lower))
    return float(norm.cdf(upper) - norm.cdf(lower))


def run(output_dir=None):
    """Run 5,000 Gaussian response draws and save a CSV plus JSON report."""
    project = Path(__file__).resolve().parents[1]
    out = Path(output_dir) if output_dir is not None else project / "results" / "inference"
    out.mkdir(parents=True, exist_ok=True)

    n = 200
    repetitions = 5000
    seed = 20261220
    rho = 0.98
    sigma = 1.0
    alpha = 0.05
    beta_star = np.array([1.0, 1.0])
    penalty = np.eye(2)
    roughness_bound = float(np.sqrt(2.0))
    lambdas = (0.0, 0.05, 0.5)
    z_critical = float(norm.ppf(1.0 - alpha / 2.0))

    grid = np.arange(n, dtype=float)
    first = np.sqrt(2.0) * np.cos(2.0 * np.pi * (grid + 0.5) / n)
    orthogonal = np.sqrt(2.0) * np.sin(2.0 * np.pi * (grid + 0.5) / n)
    second = rho * first + np.sqrt(1.0 - rho**2) * orthogonal
    design = np.column_stack((first, second))
    gram = design.T @ design / n
    target_gram = np.array([[1.0, rho], [rho, 1.0]])
    true_mean = design @ beta_star
    noise = np.random.default_rng(seed).normal(0.0, sigma, size=(repetitions, n))
    responses = true_mean[None, :] + noise

    contrasts = {
        "coefficient_1": np.array([1.0, 0.0]),
        "coefficient_2": np.array([0.0, 1.0]),
        "grouped_sum": np.array([1.0, 1.0]),
        "allocation_difference": np.array([1.0, -1.0]),
    }
    rows = []
    covariance_records = []
    max_stationarity = 0.0
    for lam in lambdas:
        hessian = gram + lam * penalty
        inverse = np.linalg.inv(hessian)
        mean_beta = inverse @ gram @ beta_star
        covariance = (sigma**2 / n) * inverse @ gram @ inverse
        fitted = (responses @ design / n) @ inverse
        residual = fitted @ hessian - responses @ design / n
        max_stationarity = max(max_stationarity, float(np.max(np.abs(residual))))
        empirical_covariance = np.cov(fitted, rowvar=False, ddof=1)
        covariance_records.append({
            "lambda": lam,
            "hessian": hessian.tolist(),
            "mean_beta_exact": mean_beta.tolist(),
            "covariance_exact": covariance.tolist(),
            "covariance_empirical_ddof1": empirical_covariance.tolist(),
            "grouped_variance_minus_individual_variance_sum_exact": float(
                np.ones(2) @ covariance @ np.ones(2) - np.trace(covariance)
            ),
            "twice_within_group_covariance_exact": float(2.0 * covariance[0, 1]),
        })

        for name, contrast in contrasts.items():
            truth = float(contrast @ beta_star)
            exact_mean = float(contrast @ mean_beta)
            exact_bias = exact_mean - truth
            variance = float(contrast @ covariance @ contrast)
            standard_deviation = float(np.sqrt(variance))
            bias_bound = float(lam * roughness_bound * np.sqrt(
                max(0.0, contrast @ inverse @ penalty @ inverse @ contrast)
            ))
            naive_width = z_critical * standard_deviation
            aware_width = naive_width + bias_bound
            estimates = fitted @ contrast
            naive_count = int(np.count_nonzero(np.abs(estimates - truth) <= naive_width))
            aware_count = int(np.count_nonzero(np.abs(estimates - truth) <= aware_width))

            def exact_coverage(width):
                return _normal_interval_probability(
                    (-width - exact_bias) / standard_deviation,
                    (width - exact_bias) / standard_deviation,
                )

            naive_exact = exact_coverage(naive_width)
            aware_exact = exact_coverage(aware_width)
            rows.append({
                "lambda": lam,
                "contrast": name,
                "truth": truth,
                "mean_exact": exact_mean,
                "mean_empirical": float(estimates.mean()),
                "bias_exact": exact_bias,
                "variance_exact": variance,
                "variance_empirical_ddof1": float(estimates.var(ddof=1)),
                "standard_deviation_exact": standard_deviation,
                "bias_bound": bias_bound,
                "naive_half_width": naive_width,
                "bias_aware_half_width": aware_width,
                "naive_coverage_exact": naive_exact,
                "naive_coverage_count": naive_count,
                "naive_coverage_mc": naive_count / repetitions,
                "naive_coverage_mc_standard_error_theoretical": float(np.sqrt(
                    naive_exact * (1.0 - naive_exact) / repetitions
                )),
                "bias_aware_coverage_exact": aware_exact,
                "bias_aware_coverage_count": aware_count,
                "bias_aware_coverage_mc": aware_count / repetitions,
                "bias_aware_coverage_mc_standard_error_theoretical": float(np.sqrt(
                    aware_exact * (1.0 - aware_exact) / repetitions
                )),
                "repetitions": repetitions,
            })

    with (out / "contrast_intervals.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (out / "fixed_design.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("row", "x1", "x2", "conditional_mean"))
        writer.writerows((i, *design[i], true_mean[i]) for i in range(n))

    report = {
        "study": "fixed-design Gaussian contrast uncertainty and regularization bias",
        "evidence_type": "synthetic Monte Carlo with analytically known distribution",
        "source_file": "code/inference_check.py",
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "chapter_result": "prop:inference-bias-interval",
        "n": n,
        "repetitions": repetitions,
        "seed": seed,
        "rho": rho,
        "sigma_known": sigma,
        "alpha": alpha,
        "beta_star": beta_star.tolist(),
        "intercept": "fixed at zero; only the two slopes are estimated",
        "penalty_matrix": penalty.tolist(),
        "roughness_beta_star_S_beta_star": float(beta_star @ penalty @ beta_star),
        "roughness_bound_R": roughness_bound,
        "lambdas_fixed_before_sampling": list(lambdas),
        "gaussian_model": "y = Z beta_star + xi; xi ~ N(0, sigma^2 I_n)",
        "objective": "||y-Z beta||^2/(2n) + lambda beta^T S beta/2",
        "estimator": "H^-1 Z^T y/n, H=Z^T Z/n+lambda S",
        "contrast_sampling_variance": "sigma^2/n^2 c^T H^-1 Z^T Z H^-1 c",
        "bias_bound_formula": "lambda R sqrt(c^T H^-1 S H^-1 c)",
        "interval_formula": "c^T beta_hat +/- (normal_quantile * sd + bias_bound)",
        "design_construction": (
            "x1_i=sqrt(2)*cos(2*pi*(i+0.5)/n); "
            "u_i=sqrt(2)*sin(2*pi*(i+0.5)/n); "
            "x2_i=rho*x1_i+sqrt(1-rho^2)*u_i; i=0,...,n-1"
        ),
        "fixed_design_gram": gram.tolist(),
        "max_gram_construction_residual": float(np.max(np.abs(gram - target_gram))),
        "max_centering_residual": float(np.max(np.abs(design.mean(axis=0)))),
        "max_stationarity_residual": max_stationarity,
        "covariance_records": covariance_records,
        "contrasts": {name: value.tolist() for name, value in contrasts.items()},
        "interval_results": rows,
        "scope": [
            "All design choices and penalty strengths are fixed before response sampling.",
            "The same 5000 noise vectors are reused across penalties for paired comparisons.",
            "No hyperparameter selection, shape constraints, or estimated noise scale is present.",
            "These intervals are not attached to the cross-validated real-data GAM fits.",
            "Exact coverage is calculated from the known Gaussian distribution; Monte Carlo counts are separate.",
            "Naive intervals ignore bias for the unpenalized target, although they are exact for the penalized mean.",
        ],
        "primary_background": [
            {
                "citation": "Marra and Wood (2012)",
                "reference": (
                    "Coverage Properties of Confidence Intervals for Generalized Additive Model Components. "
                    "Scandinavian Journal of Statistics 39(1), 53-74."
                ),
                "url": "https://doi.org/10.1111/j.1467-9469.2011.00760.x",
                "role": "Background on interval interpretation for smooth components; this synthetic study is independently specified.",
            }
        ],
        "versions": {name: importlib.metadata.version(name) for name in ("numpy", "scipy")},
        "artifacts": ["contrast_intervals.csv", "fixed_design.csv", "experiment_report.json"],
    }
    with (out / "experiment_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    return report


if __name__ == "__main__":
    result = run()
    print(json.dumps({
        "n": result["n"],
        "repetitions": result["repetitions"],
        "max_stationarity_residual": result["max_stationarity_residual"],
        "artifacts": result["artifacts"],
        "grouped_sum": [r for r in result["interval_results"] if r["contrast"] == "grouped_sum"],
    }, indent=2))

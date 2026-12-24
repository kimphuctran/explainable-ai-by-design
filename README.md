# Explainable AI by Design

**English** · [Français](README.fr.md) · [Nederlands](README.nl.md) · [Tiếng Việt](README.vi.md)

## Statistical and Geometric Foundations

Computational companion by **Kim Phuc Tran**, ENSAIT–Université de Lille, GEMTEX.

Build predictors whose displayed components belong to their computation. This repository brings together additive models, shape restrictions, geometric examples, and a reusable tabular workflow. Industrial surface inspection and biochemical case-control classification provide two reproducible applications.

The repository contains software, notebooks, data schemas, attributed benchmark data, and numerical results. The book manuscript, editable book sources, and complete worked-solutions volume are distributed separately.

## Start with an application

Use Python 3.12. From the repository directory:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r code/requirements.txt
python code/csv_workflow.py fit --data code/examples/coimbra.csv --schema code/examples/coimbra.schema.json --output runs/coimbra
python code/csv_workflow.py predict --data code/examples/coimbra.csv --bundle runs/coimbra/model.json --output runs/coimbra_reload
```

On Windows, activate the environment with `.venv\Scripts\activate`.

The first command fits and evaluates a declared procedure. The second reloads its numerical model bundle. Predictions on training rows in the reload command are an interoperability check; they are not a new held-out evaluation.

To work with your own data, copy a schema in [`code/examples/`](code/examples/), declare the target and feature units, and choose a split appropriate to the prediction occasion. The formal schema is [`code/domain.schema.json`](code/domain.schema.json). The [application guide](APPLICATION_GUIDE.md) explains the decisions and exported files.

## Explore the material

| Resource | What it helps you inspect |
|---|---|
| [Native score explorer](https://kimphuctran.github.io/explainable-ai-by-design/) | How measurements, missingness and a signed remainder enter a synthetic score |
| [Real-data notebook](code/01_Real_Data_Comparison.ipynb) | Common splits, model comparisons and native component accounting |
| [Shape notebook](code/02_Shape_Constraints.ipynb) | Correct and misspecified shape restrictions |
| [Geometry notebook](code/03_Manifold_Design.ipynb) | Coordinates, tangent directions and off-support behavior |
| [Transfer notebook](code/04_Transfer_Workflow.ipynb) | CSV schemas, frozen-model reloads, missingness and group/time splits |
| [Python programs](code/) | Estimators, application commands and verification |
| [Recorded outputs](results/) | Fold results, configuration, numerical diagnostics and figures |

See the [computational protocol](code/README.md) for exact comparison grids and evaluation definitions.

## Run the interactive explorer locally

The explorer in `docs/` is a static application with no external JavaScript or stylesheet dependencies. Serve it over HTTP from the repository directory:

```bash
python -m http.server 8000 --directory docs
```

Open `http://localhost:8000`. Its industrial score is specified for teaching, with explicit units, a missing-sensor rule and a deterministic measurement-tolerance bound. It is separate from the fitted benchmark models.

Run the numerical checks with Node.js 20 or later:

```bash
node docs/model.test.js
```

The same command can run in continuous integration without installing npm packages. It checks component reconstruction, signed remainders, the missingness rule, input validation and measurement-box perturbations. GitHub Pages can serve the `docs/` directory directly; no build step is required.

## Check or repeat the studies

```bash
python code/run_all.py --verify-only
```

This verifies saved results without repeating every model fit. To refit all numerical studies:

```bash
python code/run_all.py
```

To execute the four notebooks:

```bash
python code/run_all.py --notebooks
```

The first notebook audits and displays saved real-data results by default; set its `RUN_FULL_BENCHMARK` switch to repeat the complete nested fit. The second and third rerun the smaller studies. The fourth performs two fresh CSV fits and transfer checks.

Numerical dependencies are pinned to the recorded versions. The benchmark data are supplied locally, so the numerical programs do not need a network connection after installation. Keep `code/` and `results/` adjacent. The full nested comparison is substantially slower than the application example.

## Interpreting the outputs

An additive score can be reconstructed from its intercept and native components to numerical precision. That identity is different from predictive performance, stability across refits, scientific meaning, or usefulness to a person. The studies report these quantities separately and include cases where a less transparent comparator predicts better.

Steel Plates Faults contains seven recorded fault classes and no fault-free class. Breast Cancer Coimbra contains 116 selected case-control records; the positive label is patient status. The healthcare example is a retrospective methodological comparison. Its probabilities are not validated prospective screening risks. The interactive explorer uses an explicitly synthetic industrial model.

## Data, licensing, and citation

Original code uses the [MIT License](LICENSE). The UCI datasets retain their **CC BY 4.0** licenses and attribution notices in [`code/data/`](code/data/). Derived tables retain the corresponding dataset attribution. Third-party Python packages have their own licenses.

Use [CITATION.cff](CITATION.cff) for the software citation and record the commit used. The [research references](REFERENCES.md) identify primary work, including five coauthored XAI papers that inform the application questions. These examples do not reproduce the experiments in those papers.

[Author website](https://sites.google.com/view/kim-phuc-tran) · [ORCID](https://orcid.org/0000-0002-6005-1497) · [Implementation issues](https://github.com/kimphuctran/explainable-ai-by-design/issues)

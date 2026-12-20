# Adapting the CSV workflow to a new domain

The CSV workflow fits an additive classifier whose displayed terms reconstruct a declared class-score contrast. Start with [04_Transfer_Workflow.ipynb](04_Transfer_Workflow.ipynb): it executes both supplied examples, reloads their JSON bundles, inspects a masked record, and demonstrates group and time partitions. This guide describes the decisions needed to replace those examples with another application.

## Define the prediction occasion and measurements

Specify what one row represents, which outcome is predicted, and when its predictors become available. An equipment record collected after maintenance, for example, cannot automatically support a prediction intended before maintenance. Retain the entity identifier and observation time when repeated measurements or future prediction matter.

Prepare a CSV with numeric measurements, categorical values, and an observed target. Declare target labels as ordered strings. For binary metrics, the second label is positive. Separately declare the class and reference used for explanation. A unique, nonmissing `row_id` preserves correspondence between records and exports.

Copy a supplied schema and replace its fields. This illustrative schema describes an inspection task; its penalties are starting settings, not validated choices for a particular process.

```json
{
  "schema_version": 1,
  "name": "batch_inspection",
  "row_id": "record_id",
  "target": {
    "name": "inspection_label",
    "labels": ["accepted", "rejected"]
  },
  "features": [
    {"name": "pressure", "type": "numeric", "unit": "kPa"},
    {"name": "material", "type": "categorical", "unit": "category"}
  ],
  "split": {
    "strategy": "group", "group_column": "batch",
    "test_fraction": 0.2, "seed": 42
  },
  "model": {"basis": "spline", "ridge": 0.001, "smooth": 0.01, "group": 0},
  "explanation": {"class": "rejected", "reference": "accepted"}
}
```

The `batch` column is splitting metadata, not a predictor. The validator also excludes the target and declared row identifier from the feature list. Unit strings document measurements; they do not convert numerical values. Record any conversions and derived-variable formulas in a separate data dictionary. The complete accepted structure is [domain.schema.json](domain.schema.json).

## Choose the partition before fitting

Use `stratified` when rows are plausibly exchangeable for the intended comparison. It approximately preserves class proportions but does not recognize repeated patients, machines, or batches.

Use `group` with `group_column` to hold out whole entities. Its `test_fraction` is a fraction of groups, so unequal group sizes can produce a different fraction of test rows. Every declared class must remain represented in training.

Use `time` with `time_column` for later-record prediction. Provide unambiguous datetime values, preferably ISO 8601. Equal timestamps remain on the same side of the boundary. Optional `gap_rows` removes that many records immediately before the test boundary; it is a row count, not a duration.

The notebook's constructed example makes the distinction explicit: its group split shares no entities, whereas its strictly later time split shares ten. A combined entity-and-time evaluation needs a partition enforcing both restrictions; selecting one strategy does not enforce the other.

## Fit and preserve one reproducible run

From the repository directory, install the dependencies and run:

```bash
python -m pip install -r code/requirements.txt
python code/csv_workflow.py fit --data table.csv \
  --schema domain.json --output run_dir
python code/csv_workflow.py predict --data new.csv \
  --bundle run_dir/model.json --output predictions_dir
```

Prediction requires the declared feature columns and row identifier, when present in the schema. The target column may be omitted; if supplied, its labels must be valid and nonmissing. Keep these outputs together:

| Output | Interpretation |
|---|---|
| `model.json`, `domain.json` | Frozen transformations, numerical coefficients, label order, and schema |
| `split_membership.csv` | Training, test, and excluded source rows |
| `predictions.csv` | Class scores, probabilities, and selected score contrast |
| `native_components.csv` | Intercept and component contributions to that contrast |
| `feature_report.csv` | Training reference information and prediction-input status |
| `metrics.json`, `audit.json` | Held-out metrics, accounting checks, and solver diagnostics |

The bundle uses numerical JSON, without Python-object deserialization. Load a trusted local bundle produced by this workflow and retain its provenance. Reloading preserves the fitted computation; fitting again creates another model version.

## Understand value and missingness terms

Numeric inputs use training-fitted scales and either linear or cubic spline bases. Low-cardinality numeric columns use a linear block. Categorical inputs use training-observed category levels. Each value basis is centered on observed training values. Its entire block becomes zero when the input is missing; a typical imputed value is not displayed as an observation.

A separate missingness-status block is centered on the training missing fraction. For feature index $j$, let $m_j$ be one for a missing input and zero otherwise, let $\pi_j$ be its training missing fraction, and let $\gamma_j$ be the fitted missingness coefficient contrast. Its displayed status contribution is

$$\gamma_j(m_j-\pi_j).$$

Thus an observed record can have a nonzero status contribution. Changing to uncentered terms $\gamma_jm_j$ requires subtracting $\sum_j\gamma_j\pi_j$ from the intercept. The notebook verifies this identity on an actual exported case.

Unknown categorical levels are rejected. Numeric splines use constant boundary extrapolation, and the feature report counts inputs outside the observed numeric range. Its `missing_state_unseen_in_training` flag identifies missing inputs whose training indicator was always zero. Such a flag describes an unsupported information state, not estimated performance under that state.

## Keep fitting, tuning and interpretation separate

`model.ridge`, `smooth`, and `group` specify fixed penalties. Ridge must be positive; the other penalties are nonnegative. The command does not select them using its held-out test partition. To tune, compare candidates inside the development data using an appropriate inner split, then evaluate the frozen choice on untouched records. Fit every candidate's scales, categories, knots and reference means inside its training partition.

The final optimization residual measures stationarity under the implemented objective. It is not a sampling confidence interval. Calibration likewise requires separate data and an explicit procedure; the exported probabilities are not automatically calibrated for a new population.

For class scores $f_k(x)$ and $f_r(x)$, softmax probabilities satisfy

$$\log\{p_k(x)/p_r(x)\}=f_k(x)-f_r(x).$$

The exported contributions sum to this selected contrast, including its intercept. They do not sum to a probability. With two classes, the logistic transform of the contrast gives the chosen class probability. With more classes, one contrast alone is insufficient. Verify both score accounting and prediction metrics before interpreting a display.

## Read the corruption results without assuming uniform benefits

The completed application study uses five common outer folds, training mask rates of 0% or 15%, test mask rates of 0%, 10%, or 30%, and numeric-noise standard deviations of 0, 0.05, or 0.15 times the training standard deviation. Twenty fits produce 180 fold/condition evaluations. Penalties are fixed throughout.

At 30% test masking and noise standard deviation 0.15, the saved five-fold means are:

| Dataset | Training masks | Log loss | Balanced accuracy |
|---|---:|---:|---:|
| Steel | 0% | 1.0402 | 0.3917 |
| Steel | 15% | 1.0329 | 0.4850 |
| Coimbra | 0% | 0.5713 | 0.6838 |
| Coimbra | 15% | 0.6417 | 0.6684 |

Lower log loss is better. Training masks improved these Steel comparisons but worsened both Coimbra measures. Corruption responses were not uniformly monotone either: with 15% training masks and no added noise, Coimbra log loss was 0.5543, 0.5443, and 0.6020 at 0%, 10%, and 30% test masking. These are descriptive results for the specified draws and folds, not evidence that missing measurements are beneficial.

The full conditions, fold results and generation protocol are in [`results/application`](../results/application). Figure whiskers are fold standard deviations, not confidence intervals. Independent perturbations of recorded columns can violate algebraic or physical relationships; they do not constitute realistic interventions or establish clinical benefit.

## Preserve dataset and measurement provenance

[Steel Plates Faults, UCI](https://archive.ics.uci.edu/dataset/198/steel+plates+faults) contains 1,941 records, 27 original attributes and seven recorded fault classes, without a fault-free class. The prepared CSV combines its two complementary steel-grade indicators into one categorical variable. Where the source does not specify physical units, the schema says so rather than inventing them.

[Breast Cancer Coimbra, UCI](https://archive.ics.uci.edu/dataset/451/breast+cancer+coimbra) supplies 116 records and nine predictors: 52 controls and 64 patients. The schema follows [Table 1 of Patrício et al. (2018)](https://link.springer.com/article/10.1186/s12885-017-3877-1/tables/1) for units, including adiponectin in micrograms per millilitre, while preserving recorded numbers. The target is selected case-control status, not prospective population risk. Attribution and source details accompany the data folders.

For another application, retain the same chain of evidence: measurement definitions, declared target, appropriate partition, frozen model, reconstructed contrast, and evaluation on the intended observational units.

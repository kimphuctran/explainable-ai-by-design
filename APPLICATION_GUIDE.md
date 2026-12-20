# Apply the tabular workflow to your data

This overview identifies the main design decisions. The [detailed workflow guide](code/APPLICATION_GUIDE.md) provides a complete schema, field definitions, missingness normalization, and the recorded perturbation results.

## 1. Define one prediction occasion

Write down what one row represents, what label is available, who would use the output, and when each predictor could have been known. A fault type, a future equipment failure, and a maintenance decision are different targets. Choose the one that matches the intended use.

## 2. Prepare a CSV and a schema

Start from `code/examples/coimbra.schema.json` or `code/examples/steel.schema.json`. Each feature declares its name, type, and unit. Target labels are strings in a specified order; for a binary model, the second label is the positive class. The explanation names a target class and a comparison class.

Keep identifiers used to split repeated observations separate from the predictor list. Document derived variables in a data dictionary. In Coimbra, the supplied HOMA values have a recorded arithmetic relationship with glucose and insulin. In Steel, two complementary material indicators are recoded into one category in the application example. The main benchmark retains its original feature table; those are separate specifications.

## 3. Choose the evaluation unit

| Strategy | Typical question | Required information |
|---|---|---|
| `stratified` | Performance on other exchangeable rows from this sample | Target labels |
| `group` | Transfer to another patient, machine, or batch | A `group_column` whose groups do not cross partitions |
| `time` | Prediction after the development period | A `time_column`, prediction occasion, and a justified gap when necessary |

A group split does not establish future-period performance. An ordered split does not separate repeated people or machines automatically. If both restrictions matter, construct a combined split appropriate to the study instead of treating either option as sufficient.

## 4. Run and retain the output

```bash
python code/csv_workflow.py fit --data table.csv --schema domain.json --output runs/domain
```

Keep the schema, source-data identity, split membership, fitted bundle, and dependency versions together. The program learns preprocessing from its training partition. The saved JSON bundle contains numerical quantities needed to apply the frozen model without importing an executable serialized object.

The output includes per-class scores and probabilities, components of the selected class contrast, held-out metrics, feature treatment, split membership, and an audit record. Follow the exact field definitions in `code/README.md` and the command-line help. Contrast components sum to a log-odds difference; applying a probability link is a separate step.

Each observed-value block is centered on observed training records and is zero for a missing measurement. Its missingness-status block is the indicator minus the training missing fraction. This centering can give an observed record a nonzero missingness-status contribution; the displayed status and the signed numerical contribution answer different questions.

## 5. Check three different things

Computation: confirm that the exported intercept contrast and all component contrasts reconstruct the selected score difference. The audit separately checks the internal per-class score decompositions. Reload the model and compare predictions by record identifier. Retain the signed remainder if only a subset of components is displayed.

Statistical behavior: evaluate relevant prediction metrics on held-out records, compare a baseline on the same cases, and inspect variation across refits. Check how results change when missing measurements or realistic measurement errors occur. A controlled masking experiment does not reveal the mechanism of naturally missing data.

Application meaning: ask a domain specialist to inspect variable definitions, units, constraints, and coherent input corrections. Evaluate a specific user task when participants are available. Exact arithmetic alone does not demonstrate improved human decisions.

## 6. Adapt the model class deliberately

For tabular data, begin with a small additive representation and allow an interaction only when its joint meaning can be stated. For signals, define sensor bands or waveform features before using the tabular head, or implement an explicitly structured encoder. For images, a concept or prototype head needs separate validation of the intermediate representation. The CSV command does not create that semantic evidence automatically.

The synthetic web explorer is useful for learning score accounting. It is not a trained model that can be transferred to a factory or clinic. Use the Python workflow and your own evaluated data specification for a substantive application.

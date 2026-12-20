# Reproducible companion: Explainable AI by Design

This folder contains the model implementations, datasets, numerical studies and executed notebooks accompanying *Explainable AI by Design*. The real-data benchmark compares prediction, exact native score accounting, local surrogate behavior and component variability. Separate studies examine shape constraints, known geometry, fixed-design inference and controlled measurement corruption. For adapting the software to another dataset, start with [APPLICATION_GUIDE.md](APPLICATION_GUIDE.md).

## Run or inspect the studies

Use Python 3.12 and install the recorded package versions when an identical numerical environment is required. From this `code` directory:

```bash
python -m pip install -r requirements.txt
python run_all.py
```

The full command reruns the real-data benchmark, shape study, geometric study, fixed-design interval check and application study, then verifies their numerical artifacts. Output goes to the adjacent `results` directory. The modules also expose `run(output_dir)` functions for another destination. The expanded real-data benchmark contains 1,150 selection/final fits and 1,500 bootstrap fits; inspecting saved results is therefore a useful starting point.

To check the supplied results without repeating model fitting:

```bash
python run_all.py --verify-only
```

This mode checks the recorded numerical artifacts and their consistency with the supplied data. Neither manuscript sources nor PDF files are inputs to verification.

To execute the four notebooks and save their displayed tables and images:

```bash
python run_all.py --notebooks
```

The notebooks have different execution scopes:

| Notebook | Default computation |
|---|---|
| `01_Real_Data_Comparison.ipynb` | Audits saved benchmark probabilities, partitions, refits and native components, then displays their results. Set `RUN_FULL_BENCHMARK = True` in its first code cell to repeat the complete benchmark before auditing it. |
| `02_Shape_Constraints.ipynb` | Reruns the smaller shape study and fixed-design Gaussian interval calculation. |
| `03_Manifold_Design.ipynb` | Reruns the smaller geometric study. |
| `04_Transfer_Workflow.ipynb` | Performs two fresh CSV fits and JSON round trips, checks exported contrasts and missingness terms, demonstrates partition rules, and reads the completed application study. |

Execution captures actual standard output and rich displays. IPython is required for image displays; a Jupyter frontend is optional for viewing. Keep the notebooks and Python modules together. The supplied datasets permit offline execution after dependencies are installed. Notebook 1's default saved-result audit does not claim to refit the benchmark models.

## Implementation map

| File | Purpose |
|---|---|
| `design_models.py` | Centered spline blocks, multinomial additive objectives, joint group penalties, tensor-pair blocks, integrated monotone splines, tree models and probability metrics |
| `comparative_benchmark.py` | Nested real-data comparison, local surrogate audits, clipping sensitivity and refit dispersion |
| `shape_study.py` | Shape-constrained fits under matching and misspecified monotonicity |
| `geometric_study.py` | Fitted models on a known paraboloid, normal extensions, nearest projection and metric transport |
| `inference_check.py` | Fixed-design Gaussian calculation with known bias, variance and coverage |
| `csv_workflow.py`, `domain.schema.json` | CSV fitting/prediction and the domain schema |
| `prepare_application_data.py` | Attributed CSV examples and explicit schemas |
| `application_study.py` | Controlled missingness and recorded-column perturbation study |
| `data_audits.py` | Recorded algebraic relationships and query-relation residuals |
| `verify_experiments.py` | Gradient, projection, partition, reconstruction and saved-metric checks |
| `refresh_figures.py` | Regenerates eight study plots from saved CSVs without model fitting; notebook outputs remain unchanged |
| `design_illustrations.py` | Conceptual design diagrams, separate from the fitted studies |
| `notebook_manifest.json` | Execution records, package versions, numerical checks and source/notebook hashes |
| `transfer_notebook_manifest.json` | Detailed execution record for the CSV transfer notebook |

After changing study results, execute the corresponding notebook to update its embedded images. Running `refresh_figures.py` alone updates the external PDF/PNG figures.

## Real-data comparison

Both datasets use five common stratified outer folds, with seed `20261220`, and three inner folds, with seeds `810 + outer-fold index`. Mean inner-validation log loss selects each family's declared grid. Scaling, spline knots, component reference means and fitted transformations use only the relevant training rows. No outer-test values select a parameter.

The seven model families are:

| Family | Specification |
|---|---|
| Linear logit | Additive linear scores with ridge selection |
| GAM | Cubic additive spline scores with smoothing selection |
| Joint sparse GAM | Joint selection of smoothing and group penalties over 15 combinations |
| Pairwise GAM | Main effects plus three declared tensor-product feature pairs per dataset |
| Shallow tree | Depth two or four, with minimum leaf size selection |
| Random forest | 200 trees, with depth and leaf size selection |
| Histogram gradient boosting | 200 boosting iterations, with learning rate and maximum leaf count selection |

For the joint sparse GAM, smoothing is selected from `{0, 0.001, 0.01}` and the group penalty from `{0, 0.001, 0.01, 0.03, 0.1}`. Zero group penalty is an admissible candidate. The selected model need not be sparse. Exact grids, pair definitions and objectives are retained in `MODEL_GRIDS`, the model source and [`results/real/report.json`](../results/real/report.json). Feature-block penalties depend on the basis and scale. The real-data models do not impose monotonicity without a substantive sign assumption.

Log loss clips probabilities at `1e-12` and renormalizes each vector. Raw probabilities and clipping/zero-probability counts remain available. The Brier measure sums squared errors over all classes; in binary classification it is twice the single-event convention. Coimbra sensitivity treats patient status as positive and specificity uses controls. Fold standard deviations describe this evaluation, rather than independent-sample confidence intervals or significance tests.

### Local explanations and clipping

Every outer fold is audited using sixteen prespecified held-out anchors and five perturbation repetitions. A full local ridge surrogate is compared with a surrogate refitted on five selected slopes. Each fit targets either the same model's score contrast or its bounded probability contrast, `p_k - p_r`. These output scales define different approximation problems.

Empirical neighborhoods use observed outer-training records. The pool-size rule is `min(128, n_train, max(2*(d+2), floor(n_train/2)))`, rounded down to an even count, where `n_train` is the outer-training size and `d` is the input dimension. The pool is divided equally between surrogate fitting and evaluation: 64/64 queries for Steel and 23/23 for Coimbra. Coimbra's neighborhood therefore uses approximately half its training sample and should not be read as an infinitesimal derivative calculation.

Ambient probes perturb numeric standardized coordinates, keep low-cardinality coordinates fixed and clip to training ranges. Recorded algebraic-relation residuals show where such probes leave the observed relationships. These probes are defined query distributions, not verified physical or clinical interventions.

Tree and forest log-score contrasts are additionally evaluated with probability floors `0.01`, `0.0001`, `0.000001` and `1e-12`. A floor can change the approximation target substantially near zero probabilities. The clipping audit is separate from the fixed clipping convention used to report predictive log loss.

Monte Carlo slope dispersion takes the square root of the sum of coordinate variances over the five local fits, at a fixed predictor, anchor, neighborhood and surrogate size. Slopes use standardized input units. This describes query/fitting randomness; it is separate from variability caused by refitting the predictive model.

### Component variability across refits

Within every outer fold, fifty stratified bootstrap refits are performed for each of the linear, GAM and joint sparse GAM families. Across three families, five folds and two datasets, this gives 1,500 refits. Hyperparameters remain fixed at that fold's inner-selected settings, while the fitting pipeline is re-estimated on each bootstrap sample.

The evaluation uses up to thirty held-out anchors per fold: thirty for Steel and twenty-three or twenty-four for Coimbra. Each refit's effects are recentered on its original outer-training empirical reference. Correlation groups are frozen within the fold as connected components of the original-training graph with absolute correlation at least `0.85`.

Individual and grouped dispersion sum variances over their respective components before averaging over anchors and taking a square root. They do not divide by the number of terms. Intercept variability is reported separately. Within-group covariances can increase or decrease grouped dispersion, so grouping is not presumed to stabilize every display. The refits describe the declared resampling procedure; their spread is not automatically a confidence interval.

## Transfer workflow and controlled corruption

The CSV workflow supports numeric and categorical predictors, explicit units, ordered target labels and stratified/group/time splits. Its plain JSON bundle preserves training-fitted transformations and numerical coefficients. [`APPLICATION_GUIDE.md`](APPLICATION_GUIDE.md) documents the schema, command-line examples and interpretation of its reports.

`predictions.csv` contains class scores and probabilities. `native_components.csv` exports the chosen class contrast, including its intercept. Value blocks vanish when measurements are missing. The separate missingness-status contribution is centered: `gamma_j * (m_j - pi_j)`, where `m_j` indicates absence and `pi_j` is the training missing fraction. It can therefore be nonzero for an observed record. Unknown categories are rejected, and missing states not seen during training are reported.

The application study uses fixed penalties, five outer folds, training mask rates of 0% or 15%, test mask rates of 0%, 10% or 30%, and numeric-noise standard deviations of 0, 0.05 or 0.15 training standard deviations. Twenty fits produce 180 fold/condition evaluations. Complete conditions and outputs are in [`results/application`](../results/application).

Benefits were not uniform. With 30% test masks and noise standard deviation 0.15, adding training masks changed Steel mean log loss from 1.0402 to 1.0329 and balanced accuracy from 0.3917 to 0.4850. For Coimbra, log loss changed from 0.5713 to 0.6417 and balanced accuracy from 0.6838 to 0.6684. These are descriptive comparisons under the specified perturbations. Independent recorded-column errors can violate physical or algebraic relationships; the study does not identify a real acquisition-failure process or establish clinical benefit.

## Data provenance and targets

### Steel Plates Faults

Buscema, M., Terzi, S., and Tastle, W. (2010), UCI Machine Learning Repository, DOI [10.24432/C5J88N](https://doi.org/10.24432/C5J88N). The original attributed `data/steel_plates/Faults.NNA` and variable-name files are supplied with source details and hashes. UCI lists 1,941 rows, 27 features and seven recorded fault classes, without missing values. There is no fault-free comparison class. Original spelling, including `K_Scatch`, is retained. The official license is CC BY 4.0.

The benchmark uses the original 27 inputs. The separate application CSV combines the two complementary steel-grade indicators into one categorical column. That representation change is explicit in its schema.

### Breast Cancer Coimbra

Patrício, M., Pereira, J., Crisóstomo, J., Matafome, P., Seiça, R., and Caramelo, F. (2018), UCI Machine Learning Repository, DOI [10.24432/C52P59](https://doi.org/10.24432/C52P59). The original `data/coimbra/dataR2.csv` was downloaded from the official UCI archive; source URL, attribution and hash accompany it. The released file has 116 rows and nine quantitative predictors. Original labels `1 = healthy control` (52 records) and `2 = patient` (64 records) become benchmark labels `Y = 0` and `Y = 1`, respectively. The CSV workflow retains the original label strings and declares their order. UCI states CC BY 4.0.

The primary paper is Patrício et al. (2018), [Using Resistin, glucose, age and BMI to predict the presence of breast cancer](https://doi.org/10.1186/s12885-017-3877-1), *BMC Cancer* 18, 29. The comparison uses the 116 released records; inconsistent free-text counts are not used. Its endpoint is selected case-control status. The sample fraction is not a population prevalence estimate, and its fitted probabilities are not established prospective risk estimates.

The HOMA audit retains all recorded values. All 116 HOMA entries agree, at their displayed precision, with `0.0555*Glucose*Insulin/22.5`, equivalently `0.999*Glucose*Insulin/405`; `Glucose*Insulin/405` does not match most cells at that precision. This is an observed arithmetic dependence, not an asserted clinical or causal equation. Row-level errors are in [`coimbra_homa_check.csv`](../results/real/coimbra_homa_check.csv).

## Synthetic studies and inference

The shape study uses five seeds `9000–9004`, independent uniform inputs on `[-1,1]^3`, binary outcomes from a known logistic score, 500 training rows, 200 validation rows and 4,000 test rows. A correctly signed truth and an explicitly nonmonotone truth are compared. Integrated nonnegative spline bases and coefficient bounds establish signs over the declared domain. A grid checks the implementation; it does not supply the proof. Out-of-domain evaluation is rejected.

The geometric study uses five seeds `6000–6004`, a known paraboloid, and 1,000 training, 400 validation and 4,000 test rows. The supplied chart receives the generating geometry; the PCA chart is fitted on training inputs. Equal predictions on the manifold do not identify their normal extensions. Nearest projection is used where unique and smooth, without clipping to the sampled square. Tree/forest finite differences are finite-scale response quotients, rather than smooth derivatives.

The interval calculation fixes a two-column design, Gaussian noise variance, coefficient truth, penalty and parameter bound, using 5,000 common simulated noise vectors. It records exact Gaussian coverage alongside Monte Carlo coverage. These intervals are not attached to the selected real-data GAMs. A zero simulated count does not imply zero population coverage.

## Outputs, verification and timing

Saved results include row assignments, held-out probabilities, candidate losses, solver diagnostics, native case components, local query audits and bootstrap contributions. Synthetic outputs retain replicate results and generating equations. The execution manifests record the software and source versions used for the displayed notebooks.

Verification checks numerical gradients, projection derivatives, split isolation, native reconstruction, shape signs, probability normalization and recomputed metrics. These checks concern the implemented computations and their stated assumptions. They do not replace evaluation on the intended deployment units or a study of how users interpret the explanations.

Numerical thread pools are limited to one thread and forests use one worker. Wall time is measured with `perf_counter`, with selection, final fitting and prediction recorded separately. Times vary with machine load and software; they are not real-time deployment guarantees. Numerical rerun comparisons exclude timing columns, and small last-bit differences may occur on another platform.

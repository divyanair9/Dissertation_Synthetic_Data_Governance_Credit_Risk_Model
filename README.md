# Synthetic Data Governance and Model Risk in Credit-Risk Modelling

This repository contains the code, experiment outputs and supporting analysis for an MSc dissertation at Liverpool John Moores University. The study examines how controlled errors in AI-generated synthetic training data affect downstream credit-risk models, and how synthetic-data quality checks perform under a declared generation objective.

The empirical experiment uses the **Type A population-representative objective** and the LendingClub accepted-loans dataset. It compares two tabular data synthesisers, **CTGAN** and **Gaussian Copula**, and evaluates the resulting synthetic data with an **XGBoost** credit-risk model.

## Repository structure

```text
.
├── MRP_sprint_kaggle.ipynb       # Kaggle notebook for the experiment
├── config.yaml                   # Full configuration
├── config_sprint.yaml            # Configuration used for the reported runs
├── run_sprint.sh                 # Runs the complete experiment pipeline
├── requirements.txt              # Python dependencies
├── src/                          # Data, generators, artefacts, models and analysis
├── scripts/                      # Data, baseline, experiment, analysis and SHAP steps
├── scripts_recalibrated/         # Exploratory post-hoc gate recalibration
├── tests/                        # Pipeline smoke test
├── notebooks/EDA.ipynb           # Exploratory data analysis
└── results_archive/              # Saved results from the three reported runs
```

## Requirements and setup

The project was run with Python 3.12 and SDV 2.2.0. The LendingClub dataset is not included in this repository.

Create and activate a virtual environment, then install the dependencies:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt "sdv==2.2.0"
```

Download the LendingClub accepted-loans file, `accepted_2007_to_2018Q4.csv.gz`, from the [LendingClub dataset on Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club) and place it in `data/raw/`.

## Running the experiment

Run the full pipeline from the repository root:

```bash
bash run_sprint.sh data/raw/accepted_2007_to_2018Q4.csv.gz
```

The script runs the smoke test, prepares the data and partitions, fits the real-data baselines, runs the 24 artefact cells for both synthesisers, performs the hypothesis analysis and produces SHAP diagnostics. This is the full experiment; it generates synthetic data and trains models.

The reported results use `config_sprint.yaml`, which sets 25,000 records for each data partition and 50 CTGAN epochs. `config.yaml` contains the larger design of 50,000 records and 100 CTGAN epochs. The master random seed is `20260818`.

## Re-running the analysis only

When the experiment outputs already exist, the final statistical analysis can be rerun without generating synthetic data or retraining models:

```bash
python scripts/run_05_analysis.py --config config_sprint.yaml
```

This step reads `results/experiment_rows.csv` and `results/clean_baseline_metrics.csv`, then writes the updated `results/analysis.json` and `results/table_results_by_condition.csv`. It expects the saved files to be in the results directory specified by the configuration.

## Hypothesis analysis

The analysis is implemented in `src/analysis.py` and run by `scripts/run_05_analysis.py`.

| Hypothesis | Analysis |
|---|---|
| H1 — Severity | Checks whether pooled mean absolute Expected Loss distortion increases across the three severity levels. A bootstrap confidence interval is also calculated for the AUC propagation slope. |
| H2 — Tail sensitivity | Compares the paired difference `|Δtail_EL%| − |ΔEL%|` across the 60 tail-condition draws. The bootstrap confidence interval for the mean difference is used for the pre-specified H2 decision rule. A sign test is also reported as a supplementary directional check. |
| H3 — Hidden dependency distortion | Measures the share of dependency-distortion draws that pass marginal MMD but fail the multivariate Fréchet gate, alongside mean absolute Expected Loss distortion. |
| H4 — Governance effectiveness | Reports the Gate Detection Rate (GDR), False Positive Rate (FPR) on held-out clean synthetic draws and Benefit Ratio (BR). |

The H2 sign test uses `scipy.stats.binomtest`. It counts whether the tail Expected Loss error is larger or smaller than the overall Expected Loss error; it does not replace the bootstrap confidence interval or the pre-specified H2 decision rule. The results are saved in `analysis.json`, including `sign_test_p`, `median_difference`, `n_tail_larger` and `n_portfolio_larger`.

## Saved results

The `results_archive/` directory contains the three runs reported in the dissertation:

| File | Description |
|---|---|
| `primary_run_kaggle.zip` | Primary run performed in a Kaggle CPU notebook. |
| `run1.zip` | First replication performed on a separate Linux machine. |
| `run3.zip` | Second replication performed on a macOS machine. |
| `recalibration_results.csv` | Exploratory post-hoc gate recalibration results across the three runs. |
| `recalibrated_thresholds.json` | Thresholds used in the exploratory recalibration. |

The three experiment archives contain the saved run-level outputs, including `analysis.json`, `experiment_rows.csv`, `table_results_by_condition.csv`, `clean_baseline_metrics.csv`, `gate_thresholds.json`, `real_baseline.json`, `artefact_metadata.json`, `shap_diagnostics.json` and `target_definition.json`. They also include the run log or environment details.

Key output files from a full run are:

| File | Contents |
|---|---|
| `results/analysis.json` | H1–H4 statistics and hypothesis verdicts. |
| `results/experiment_rows.csv` | Draw-level results for the artefact conditions. |
| `results/table_results_by_condition.csv` | Results grouped by synthesiser, artefact condition and severity. |
| `results/clean_baseline_metrics.csv` | Clean synthetic baseline measurements and gate results. |
| `results/gate_thresholds.json` | Quality-gate thresholds. |
| `results/shap_diagnostics.json` | SHAP feature-attribution diagnostics. |

## Exploratory gate recalibration

The post-hoc recalibration is a separate exploratory analysis. It re-scores saved gate measurements using thresholds estimated from clean synthetic draws in the other two runs. It does not generate new synthetic data or retrain the downstream models.

For example, after placing each run's extracted results in its own directory, run:

```bash
python scripts_recalibrated/run_06_recalibration.py \
  --runs Kaggle=results_kaggle "Run 1=results_run1" "Run 3=results" \
  --out results_calibrated
```

The script writes `recalibration_results.csv` and `recalibrated_thresholds.json` to the output directory.

## Notes

- The cleaned dataset contains 1,345,310 loans with resolved outcomes. `Charged Off` is treated as default and `Fully Paid` as non-default; other loan statuses are excluded.
- Three disjoint, stratified partitions of 25,000 records are used for generator training, real-data model training and testing in the reported configuration.
- Missing DTI and employment-length values are imputed using medians calculated from all resolved records before partitioning. The test partition therefore contributes to the imputation values; this is documented as a limitation in the dissertation.
- Each architecture–condition–severity cell has one generator fit and five sampling draws. The draws share the same fitted generator, so they should not be interpreted as independent generator fits.
- The reported Expected Loss measure is a simplified loan-level estimate using a fixed LGD of 40% and loan amount as an EAD proxy. It is not a calculation of regulatory capital or accounting provisions.
- The primary run and two replications use the same cleaned data and partitions but different generator fits and synthetic draws. CTGAN results showed variation across execution environments.
- The LendingClub dataset is not redistributed here. Users must obtain it from the dataset source and comply with its terms.



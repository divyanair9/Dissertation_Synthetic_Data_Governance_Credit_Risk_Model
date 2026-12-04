#!/usr/bin/env bash
# Full study; each step resumes if interrupted.
set -e
CSV="${1:?path to accepted_2007_to_2018Q4.csv required}"
export MRP_CONFIG=config_sprint.yaml

python tests/smoke_test.py
python scripts/run_01_data.py --raw "$CSV" --config config_sprint.yaml
python scripts/run_03_baselines.py --config config_sprint.yaml
for c in dependency_distortion tail_truncation tail_overrepresentation diversity_loss; do
  python scripts/run_04_experiment.py --config config_sprint.yaml --condition "$c"
done
python scripts/run_05_analysis.py --config config_sprint.yaml
python scripts/run_06_shap.py --config config_sprint.yaml

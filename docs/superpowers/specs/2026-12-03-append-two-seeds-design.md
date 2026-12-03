# Design: Append Two Random Seeds to the Quantile Mapping Matrix

## Goal

Extend the completed quantile-mapping comparison from three to five independent random seeds per task/model/condition group, preserving the existing results and appending only seeds `20261019` and `20261020`.

## Existing experiment

- Results live in `创新点二实验副本/results/quantile_mapping_formal_3seeds/`.
- The existing seed range is `20261016`–`20261018`.
- Each run uses 100 source-pretraining epochs and 100 target-fine-tuning epochs.
- Each seed independently initializes and pretrains its model; no pretrained checkpoint is shared.
- The matrix covers 3 transfer tasks, 7 models, and 2 conditions (42 groups).

## Chosen approach

Extend the current results in place using `--resume`. Update resume configuration validation to allow an increase in `runs` only, while requiring all other run settings, data-row metadata, and time-mark metadata to match the saved configuration. Reject a reduced run count or any other setting change. Existing run keys must remain a subset of the expanded expected key set; completed runs are preserved, and only missing keys are executed.

The existing reconciliation logic remains responsible for recovering incomplete loss or prediction rows. The runner updates `run_config.json` to five seeds and appends complete loss, prediction, and metric records for the two new seeds. Then regenerate summaries, paired tests, prediction plots, and the final Markdown report from the unified five-seed dataset.

## Alternatives considered

1. **Extend the existing results directory (selected):** retains one canonical configuration and dataset; only missing seeds run. Requires a narrowly scoped resume-compatibility change.
2. **Run an extra-seed directory and merge files:** avoids modifying resume behavior but adds manual merge and duplicate/missing-row risks.
3. **Restart all five seeds:** simpler orchestration but wastes the already completed 126 runs.

## Validation and acceptance

- Add a regression test that starts with one seed, resumes with a larger run count, and verifies that the old result remains while only the new seed is added.
- Verify that resume rejects changes to settings other than the run-count extension.
- Run the existing suite and the extension test.
- Execute the new seeds on CUDA using the same task/model/condition/epoch settings; fail loudly on an error and preserve completed records for safe resume.
- Confirm 210 unique metric rows, five seeds in each of 42 groups, finite metrics, 42,000 loss rows, and 151,200 prediction rows.
- Regenerate the report and confirm paired tests use five seeds, all report links exist, and the original `实验代码/` hashes remain unchanged.

The observed mean runtime of the previous matrix implies approximately 2.75 hours for the 84 additional independent runs; this is an estimate, not a deadline.

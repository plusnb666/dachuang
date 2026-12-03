# Quantile-Mapping-Only Workspace Cleanup

## Goal

Keep the repository's original research materials intact while replacing the generated, mixed-method Innovation 2 copy with a clean package containing only the completed five-seed quantile-mapping experiment.

## Current Context

The desktop repository contains its original tracked source, data, DANN example, papers, teaching documents, and research notes. It also contains an untracked `创新点二实验副本/` with an earlier mixed-method experiment (Min-Max, standardization, quantile mapping, and output recalibration), plus an untracked mixed-method summary. The final five-seed quantile-mapping implementation, results, and report are in the `quantile-mapping-experiments` worktree.

## Approved Approach

Replace only the generated mixed-method deliverables in the desktop repository with the verified quantile-only deliverables:

- Rebuild `创新点二实验副本/` from the final quantile-mapping implementation and five-seed formal results.
- Keep only the quantile runner, analysis/diagnostic/mapping/model support modules, their focused tests, the experiment README, formal result files, and the model/data dependencies actually required by those files.
- Remove the old mixed-method entry points and pilot/validation outputs from this generated copy.
- Publish the quantile-only report as `创新点二分位数映射实验结果.md` at the desktop repository root. Remove the old generated mixed-method `创新点二实验结果汇总.md` rather than leave conflicting conclusions.

## Explicitly Preserved

- Every original tracked file and directory in the desktop repository, including `实验代码/`, `DANN_mnist_m/`, `docs/`, `文献/`, `迁移学习介绍/`, and existing research/teaching documents.
- The user-provided `Cache_-40f0695da884f42c.jpg`.
- The isolated worktree containing the canonical experiment, results, report, and commits.

The cleanup must not modify the original source files. The copied model/data dependency closure inside `创新点二实验副本/` is allowed to be pruned to the files required to run and test the quantile experiment; the original versions remain untouched in `实验代码/`.

## Alternatives Considered

1. **Replace generated mixed outputs in place (selected):** removes the conflicting experiment content while leaving original materials and screenshot untouched.
2. Archive the old mixed outputs: preserves them but does not satisfy the request to remove other research content.
3. Add a new clean folder and leave the old copy in place: avoids deletion but leaves the requested clutter.

## Validation and Safety

- Build and inspect the replacement before removing the exact generated folder and mixed report.
- Run the focused experiment unit suite from the cleaned copy.
- Verify the formal result matrix still contains 210 metric runs, 42 groups with five seeds each, 42,000 loss rows, and 151,200 prediction rows.
- Verify Markdown links resolve from the desktop repository root.
- Compare SHA-256 hashes for the original `实验代码/power_dataset.py` and `实验代码/typical_models.py` before and after cleanup.
- Confirm tracked source/material files remain unchanged and the user-provided screenshot remains present.

## Non-Goals

- Do not delete or rewrite original source, data, literature, research plans, or teaching materials.
- Do not change experiment methodology, retrain models, or alter the canonical worktree results.
- Do not commit the cleaned desktop deliverables unless separately requested.

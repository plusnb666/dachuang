# Quantile-Mapping-Only Workspace Cleanup Implementation Plan

> **For agentic workers:** REQUIRED: Load and follow `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the generated mixed-method experiment copy in the desktop repository with the verified quantile-mapping-only package and report, while preserving all original materials.

**Architecture:** Assemble an allowlisted staging copy from the canonical quantile worktree commit, including only quantile experiment modules, their tests, formal five-seed results, and the model/data dependency closure. Validate the staged copy before removing the exact generated desktop copy and mixed-method report; then install the clean package and quantile-only report.

**Tech Stack:** PowerShell, Git, Python 3.10, `unittest`, CSV and Markdown validation.

---

## Files and Responsibilities

| Path | Responsibility |
|---|---|
| `C:\Users\nbplus\Desktop\电力负荷预测任务中迁移学习类型研究\创新点二实验副本\` | Final quantile-only experiment package and five-seed result set. |
| `C:\Users\nbplus\Desktop\电力负荷预测任务中迁移学习类型研究\创新点二分位数映射实验结果.md` | Final report at the desktop repository root. |
| `C:\Users\nbplus\Desktop\电力负荷预测任务中迁移学习类型研究\创新点二实验结果汇总.md` | Old generated mixed-method report; remove after the quantile-only report is staged and verified. |
| `C:\Users\nbplus\.config\superpowers\worktrees\电力负荷预测任务中迁移学习类型研究\quantile-mapping-experiments\创新点二实验副本\` | Canonical source of the experiment, tests, formal results, and model dependency snapshot. |
| `C:\Users\nbplus\.copilot\session-state\d3019e1a-50cb-4c3c-8f6d-8af81808e38c\files\quantile-only-cleanup-staging\` | Temporary allowlisted staging directory; remove after successful installation and verification. |

Original tracked repository content and `Cache_-40f0695da884f42c.jpg` are out of scope and must remain unchanged.

### Task 1: Capture the preservation baseline

**Files:**
- Read only: `C:\Users\nbplus\Desktop\电力负荷预测任务中迁移学习类型研究\实验代码\power_dataset.py`
- Read only: `C:\Users\nbplus\Desktop\电力负荷预测任务中迁移学习类型研究\实验代码\typical_models.py`
- Read only: `C:\Users\nbplus\Desktop\电力负荷预测任务中迁移学习类型研究\Cache_-40f0695da884f42c.jpg`

- [x] **Step 1: Confirm generated targets are still the reviewed untracked artifacts**

Run:

```powershell
$root = 'C:\Users\nbplus\Desktop\电力负荷预测任务中迁移学习类型研究'
git -C $root status --short
git -C $root ls-files --error-unmatch -- '创新点二实验副本' '创新点二实验结果汇总.md'
```

Expected: the first command shows the two targets as untracked; the second reports that they are not tracked. Record the full status output as the baseline, including the already-existing untracked screenshot and `docs/superpowers/` folders. Stop if either target is tracked or the status shows unexpected edits inside them.

- [x] **Step 2: Record source hashes and screenshot presence**

Run:

```powershell
$root = 'C:\Users\nbplus\Desktop\电力负荷预测任务中迁移学习类型研究'
Get-FileHash (Join-Path $root '实验代码\power_dataset.py'), (Join-Path $root '实验代码\typical_models.py') -Algorithm SHA256
Test-Path -LiteralPath (Join-Path $root 'Cache_-40f0695da884f42c.jpg')
```

Expected: hashes equal `1FB8B32EC9B07D801F94E5572DFDFCD0377376987CC563A17A185CEA0F2D9EB4` and `D3A43B930BB41DECB4D194C8F2EF230311D0D2AAEF1DB1F43699668354949FE3`; screenshot presence is `True`.

### Task 2: Assemble an allowlisted quantile-only staging copy

**Files:**
- Create under the session staging directory:
  - `创新点二实验副本\experiments\README.md`
  - `创新点二实验副本\experiments\analyze_quantile_mapping.py`
  - `创新点二实验副本\experiments\domain_diagnostics.py`
  - `创新点二实验副本\experiments\model_factory.py`
  - `创新点二实验副本\experiments\quantile_mapping.py`
  - `创新点二实验副本\experiments\run_quantile_mapping.py`
  - `创新点二实验副本\experiments\tests\test_analysis.py`
  - `创新点二实验副本\experiments\tests\test_domain_diagnostics.py`
  - `创新点二实验副本\experiments\tests\test_model_factory.py`
  - `创新点二实验副本\experiments\tests\test_quantile_mapping.py`
  - `创新点二实验副本\experiments\tests\test_runner.py`
  - `创新点二实验副本\results\quantile_mapping_formal_3seeds\` (all committed files)
  - `创新点二实验副本\实验代码\` containing only the dependencies listed below
  - `创新点二分位数映射实验结果.md`

- [x] **Step 1: Create an empty staging directory**

Run:

```powershell
$stage = 'C:\Users\nbplus\.copilot\session-state\d3019e1a-50cb-4c3c-8f6d-8af81808e38c\files\quantile-only-cleanup-staging'
if (Test-Path -LiteralPath $stage) { throw "Staging path already exists: $stage" }
New-Item -ItemType Directory -Path $stage | Out-Null
```

Expected: one empty staging directory is created. Do not reuse or clear an existing path.

- [x] **Step 2: Copy only the committed quantile experiment files and report**

Set `$source` to:

```powershell
$source = 'C:\Users\nbplus\.config\superpowers\worktrees\电力负荷预测任务中迁移学习类型研究\quantile-mapping-experiments'
```

Create staging subdirectories and copy only the paths in the file list above from `$source\创新点二实验副本\experiments` and `$source\创新点二实验副本\results\quantile_mapping_formal_3seeds`. Copy the report from `$source\创新点二分位数映射实验结果.md` to `$stage\创新点二分位数映射实验结果.md`. Do not copy untracked pilot outputs, `analyze_results.py`, `innovation2_experiment.py`, caches, or IDE settings.

Expected: the staged experiment folder has exactly six top-level experiment files and five test files; the staged results folder contains the full committed formal five-seed outputs.

- [x] **Step 3: Copy only model and data dependencies**

Under staged `创新点二实验副本\实验代码`, copy these exact files from the canonical worktree copy:

```text
__init__.py
typical_models.py
dealt_data\panama_power.csv
dealt_data\tetouan_region1_power.csv
dealt_data\tetouan_region2_power.csv
dealt_data\tetouan_region3_power.csv
promising_models\TCN_fc.py
promising_models\my_Transformer.py
promising_models\Informer_model\__init__.py
promising_models\Informer_model\my_Informer_2.py
promising_models\Informer_model\Informer_models\__init__.py
promising_models\Informer_model\Informer_models\attn.py
promising_models\Informer_model\Informer_models\decoder.py
promising_models\Informer_model\Informer_models\embed.py
promising_models\Informer_model\Informer_models\encoder.py
promising_models\Informer_model\utils\__init__.py
promising_models\Informer_model\utils\masking.py
```

Expected: no per-task prediction scripts, unrelated model files, data caches, `.idea`, or `__pycache__` files are present in the staged dependency copy. Keep the desktop repository's original `实验代码\` untouched.

### Task 3: Verify the staged package before replacement

**Files:**
- Verify: staged package and staged report only.

- [x] **Step 1: Run the focused suite from the staging copy**

Run:

```powershell
$stageCopy = 'C:\Users\nbplus\.copilot\session-state\d3019e1a-50cb-4c3c-8f6d-8af81808e38c\files\quantile-only-cleanup-staging\创新点二实验副本'
Set-Location $stageCopy
& 'C:\Users\nbplus\miniconda3\envs\transfer-power\python.exe' -m unittest discover -s '.\experiments\tests' -v
```

Expected: all 31 tests pass. If imports fail, do not delete the desktop copy; correct the dependency allowlist and repeat the staging verification.

- [x] **Step 2: Verify formal result counts and report links in staging**

Check `raw_metrics.csv` has 210 rows, `loss_curves_raw.csv` has 42,000 rows, and `prediction_series.csv` has 151,200 rows. Confirm there are 210 unique task/model/condition/seed keys, 42 groups, five seeds per group, and finite MAE/MAPE/RMSE/R² values. Resolve every relative Markdown link from the staging root; expected missing links: zero.

### Task 4: Replace only the generated mixed-method deliverables

**Files:**
- Replace: `C:\Users\nbplus\Desktop\电力负荷预测任务中迁移学习类型研究\创新点二实验副本\`
- Create: `C:\Users\nbplus\Desktop\电力负荷预测任务中迁移学习类型研究\创新点二分位数映射实验结果.md`
- Remove: `C:\Users\nbplus\Desktop\电力负荷预测任务中迁移学习类型研究\创新点二实验结果汇总.md`

- [x] **Step 1: Recheck the exact deletion targets immediately before removal**

Verify both targets resolve exactly to the desktop repository root, are still untracked, and contain only the reviewed generated copy and mixed-method report. Do not use wildcard paths. Stop if either target has become tracked or contains newly added user material.

- [x] **Step 2: Remove only the reviewed generated copy and mixed summary**

After the staged package has passed Task 3, remove only the exact paths `...\创新点二实验副本` and `...\创新点二实验结果汇总.md`. Do not touch sibling directories or files.

- [x] **Step 3: Install the staged quantile-only copy and report**

Copy staged `创新点二实验副本\` and `创新点二分位数映射实验结果.md` into the desktop repository root. Preserve the staged directory structure so the report's relative links to `创新点二实验副本/results/quantile_mapping_formal_3seeds/` resolve.

Expected: the root contains the quantile-only report and package; the mixed-method report and non-quantile experiment outputs are absent.

### Task 5: Verify the installed workspace and clean staging

**Files:**
- Verify: desktop repository package, report, and preserved original materials.
- Remove: session staging directory only after all checks pass.

- [x] **Step 1: Run tests and validate outputs from the installed copy**

Run the same `unittest discover` command from:

```text
C:\Users\nbplus\Desktop\电力负荷预测任务中迁移学习类型研究\创新点二实验副本
```

Expected: 31 tests pass; the 210/42/5, 42,000, and 151,200 record assertions pass; all Markdown links resolve.

- [x] **Step 2: Verify original materials remain unchanged**

Recompute both source hashes and compare them to the values from Task 1. Confirm `Cache_-40f0695da884f42c.jpg` still exists. Run `git status --short` and confirm there are no modified/deleted tracked files; the pre-existing untracked items remain, the old mixed-method targets are gone, and the quantile-only package and report are present.

- [x] **Step 3: Remove the exact staging directory**

After all checks pass, remove only:

```text
C:\Users\nbplus\.copilot\session-state\d3019e1a-50cb-4c3c-8f6d-8af81808e38c\files\quantile-only-cleanup-staging
```

Expected: staging is absent; the installed quantile-only package and report remain present.

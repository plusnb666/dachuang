import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import ConcatDataset, WeightedRandomSampler

from experiments.run_quantile_mapping import DomainData
from experiments.run_quantile_multisource import (
    _expected_run_keys,
    _write_or_validate_config,
    build_source_samplers,
    prepare_multisource_data,
)


SOURCE_TASKS = (
    "panama2tetouan_region1",
    "region2_2_region1",
    "region3_2_region1",
)


def make_values(rows, offset):
    hours = np.arange(rows, dtype=np.float32)
    return np.column_stack(
        [
            offset + 10.0 + np.sin(hours / 12.0),
            20.0 + np.cos(hours / 24.0),
            40.0 + np.sin(hours / 48.0),
            5.0 + np.cos(hours / 8.0),
        ]
    ).astype(np.float32)


def make_domain(name, values, start="2020-01-01"):
    timestamps = pd.date_range(start, periods=len(values), freq="h")
    marks = np.column_stack(
        [
            timestamps.month,
            timestamps.day,
            timestamps.dayofweek,
            timestamps.hour,
        ]
    )
    return DomainData(
        name=name,
        values=values,
        time_marks=marks,
        day_ids=timestamps.normalize().asi8 // (24 * 60 * 60 * 1_000_000_000),
        timestamps=timestamps,
        time_mark_source="csv_timestamp",
    )


class MultisourcePreparationTests(unittest.TestCase):
    def test_expected_run_keys_match_saved_quantile_conditions(self):
        expected = _expected_run_keys(
            models=("LSTM",),
            runs=1,
            seed_base=20261016,
        )

        self.assertEqual(
            expected,
            {
                ("multisource_to_tetouan_region1", "LSTM", condition, 20261016)
                for condition in (
                    "quantile_equal",
                    "quantile_pearson",
                    "quantile_mmd_rbf",
                    "quantile_peak_hour_overlap",
                )
            },
        )

    def test_multisource_script_help_works_from_copy_root(self):
        script = Path(__file__).resolve().parents[1] / "run_quantile_multisource.py"
        result = subprocess.run(
            [sys.executable, str(script), "--help"],
            cwd=script.parents[1],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--results-dir", result.stdout)
        self.assertIn("--resume", result.stdout)

    def test_resume_rejects_changed_run_settings(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            results_dir = Path(temporary_directory)
            settings = {"runs": 5, "seed_base": 20261016, "source_epochs": 100}
            config = {"settings": settings, "source_rows": {"source": 1800}}
            _write_or_validate_config(results_dir, config, resume=False)

            changed = {
                "settings": {**settings, "source_epochs": 99},
                "source_rows": {"source": 1800},
            }
            with self.assertRaisesRegex(ValueError, "configuration mismatch"):
                _write_or_validate_config(results_dir, changed, resume=True)

    def make_inputs(self, target_test_offset=0.0):
        source_domains = {
            task: make_domain(
                task, make_values(2000 + index * 100, 100.0 + index * 20.0)
            )
            for index, task in enumerate(SOURCE_TASKS)
        }
        target_values = make_values(894, 1000.0)
        target_values[-720:, 0] += target_test_offset
        target_domain = make_domain("tetouan_region1_power", target_values)
        return source_domains, target_domain

    def test_prepares_aligned_target_splits_and_training_only_scores(self):
        source_domains, target_domain = self.make_inputs()
        changed_sources, changed_test_target = self.make_inputs(target_test_offset=5000.0)

        prepared = prepare_multisource_data(source_domains, target_domain)
        changed = prepare_multisource_data(changed_sources, changed_test_target)

        self.assertIsInstance(prepared.source_train, ConcatDataset)
        self.assertEqual(
            len(prepared.source_train),
            sum(prepared.source_lengths.values()),
        )
        self.assertEqual(len(prepared.target_train), 168)
        self.assertEqual(len(prepared.target_test), 720)
        self.assertTrue(
            prepared.target_test_timestamps.equals(changed.target_test_timestamps)
        )
        self.assertEqual(prepared.similarity_scores, changed.similarity_scores)
        self.assertEqual(prepared.transform.target_fit_rows, 173)
        self.assertEqual(
            prepared.transform.target_scaler.mean_.tolist(),
            changed.transform.target_scaler.mean_.tolist(),
        )
        self.assertEqual(
            [row["target_fit_rows"] for row in prepared.diagnostic_rows if row["stage"] == "after"],
            [173] * len(SOURCE_TASKS),
        )

    def test_builds_deterministic_weighted_sampler_for_each_fusion_rule(self):
        source_lengths = {
            SOURCE_TASKS[0]: 10,
            SOURCE_TASKS[1]: 20,
            SOURCE_TASKS[2]: 40,
        }
        scores = {
            "pearson": dict(zip(SOURCE_TASKS, (0.2, 0.6, 0.9))),
            "mmd_rbf": dict(zip(SOURCE_TASKS, (0.3, 0.1, 0.2))),
            "peak_hour_overlap": dict(zip(SOURCE_TASKS, (0.1, 0.5, 0.8))),
        }

        first = build_source_samplers(source_lengths, scores, seed=7)
        second = build_source_samplers(source_lengths, scores, seed=7)

        self.assertEqual(set(first), {
            "quantile_equal",
            "quantile_pearson",
            "quantile_mmd_rbf",
            "quantile_peak_hour_overlap",
        })
        for condition, (source_weights, sampler) in first.items():
            self.assertIsInstance(sampler, WeightedRandomSampler)
            self.assertEqual(sampler.num_samples, sum(source_lengths.values()))
            self.assertTrue(torch.equal(sampler.weights, second[condition][1].weights))
            offset = 0
            for source, length in source_lengths.items():
                observed_mass = float(sampler.weights[offset : offset + length].sum())
                self.assertAlmostEqual(observed_mass, source_weights[source])
                offset += length


if __name__ == "__main__":
    unittest.main()

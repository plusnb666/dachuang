import inspect
import unittest
from pathlib import Path

import torch

from experiments.model_factory import (
    MODEL_NAMES,
    build_model,
    forward_model,
    model_input,
)


COPY_ROOT = Path(__file__).resolve().parents[2]


class ModelFactoryTests(unittest.TestCase):
    def test_every_registered_model_returns_one_prediction_per_sample(self):
        x = torch.randn(2, 5, 4)
        for name in MODEL_NAMES:
            with self.subTest(model=name):
                model = build_model(name, feature_count=4, sequence_length=5)
                self.assertTrue(
                    Path(inspect.getfile(type(model))).resolve().is_relative_to(
                        COPY_ROOT.resolve()
                    )
                )
                model.eval()
                with torch.no_grad():
                    output = forward_model(model, name, x, start_hour=0)
                self.assertEqual(tuple(output.shape), (2, 1))
                self.assertTrue(torch.isfinite(output).all())

    def test_unknown_model_name_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unsupported model"):
            build_model("not-a-model", feature_count=4, sequence_length=5)

    def test_informer_uses_provided_calendar_marks(self):
        x = torch.randn(2, 5, 4)
        marks = torch.ones(2, 5, 4, dtype=torch.long)
        marks[:, :, 2] = 0
        marks[:, :, 3] = torch.arange(5)
        _, returned_marks = model_input("Informer", x, time_marks=marks)
        self.assertTrue(torch.equal(returned_marks, marks))


if __name__ == "__main__":
    unittest.main()

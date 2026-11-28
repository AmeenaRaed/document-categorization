import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from datasets import ClassLabel, Dataset, DatasetDict, Features, Sequence, Value

import evaluate
import train
from models.text_classifier import LABEL_IDS
from utils.evaluation import ClassificationMetrics, dataset_batches, evaluate_batches


def labels(*indices):
    result = np.zeros(len(LABEL_IDS))
    result[list(indices)] = 1
    return result


class EvaluationTests(unittest.TestCase):
    def test_training_saves_validation_metrics(self):
        features = Features({"text": Value("string"), "labels": Sequence(ClassLabel(names=LABEL_IDS))})
        split = Dataset.from_dict({"text": ["law"], "labels": [[0]]}, features=features)
        dataset = DatasetDict({"train": split, "validation": split})
        batches = [(None, np.array([labels(0)]))]

        def model(inputs, training):
            return np.array([labels(0)])

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "model"
            args = ["train.py", "--output", str(output)]
            with (
                patch("sys.argv", args),
                patch.object(train, "combine_datasets", return_value=dataset),
                patch.object(train, "get_tokenizer"),
                patch.object(train, "preprocess_dataset", side_effect=lambda value: value),
                patch.object(train, "make_tf_dataset", return_value=batches),
                patch.object(train, "build_classifier", return_value=model),
                patch.object(train, "fine_tune_model", return_value={"unfrozen_layers": 1}),
                patch.object(train, "save_classifier", side_effect=lambda model, tokenizer, path: path.mkdir()),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                train.main()
            report = json.loads((output / "performance_metrics.json").read_text())
            self.assertEqual(report["split"], "validation")
            self.assertEqual(report["overall"]["micro"]["f1"], 1)

    def test_micro_macro_and_threshold(self):
        truth = np.array([labels(0, 1), labels(1)])
        probabilities = np.zeros_like(truth)
        probabilities[0, :3] = [0.9, 0.5, 0.8]
        probabilities[1, 1] = 0.9
        metrics = evaluate_batches(lambda inputs, training: probabilities, [(None, truth)]).result()
        self.assertEqual(metrics["samples"], 2)
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertEqual(metrics["errors"][0]["false_positives"], 0)
        self.assertEqual(metrics["errors"][1]["false_negatives"], 1)
        self.assertEqual(metrics["errors"][2]["false_positives"], 1)
        self.assertAlmostEqual(metrics["micro"]["precision"], 2 / 3)
        self.assertAlmostEqual(metrics["micro"]["recall"], 2 / 3)
        self.assertAlmostEqual(metrics["micro"]["f1"], 2 / 3)
        self.assertAlmostEqual(metrics["macro"]["precision"], 2 / 21)
        self.assertAlmostEqual(metrics["macro"]["recall"], 1.5 / 21)
        self.assertAlmostEqual(metrics["macro"]["f1"], (1 + 2 / 3) / 21)

    def test_merge_and_empty_or_invalid_predictions(self):
        first, second = ClassificationMetrics(), ClassificationMetrics()
        first.update([labels(0)], [labels(0)], 0.5)
        second.update([labels(1)], [labels(2)], 0.5)
        first.merge(second)
        self.assertEqual(first.result()["samples"], 2)
        self.assertEqual(first.result()["accuracy"], 0.5)
        self.assertEqual(first.result()["micro"]["f1"], 0.5)
        with self.assertRaisesRegex(ValueError, "empty"):
            evaluate_batches(None, [])
        with self.assertRaisesRegex(ValueError, "probabilities"):
            first.update([labels(0)], [np.full(len(LABEL_IDS), np.nan)], 0.5)

    def test_variable_length_inputs_are_padded(self):
        from tests.test_training_pipeline import small_dataset, small_tokenizer

        dataset = small_dataset()["train"]
        metadata = {"padding": False, "max_length": 12, "truncation": True, "add_special_tokens": True}
        inputs, truth = next(dataset_batches(dataset, small_tokenizer(), metadata, 2))
        np.testing.assert_array_equal(inputs["attention_mask"], [[1, 1], [1, 0]])
        self.assertEqual(truth.shape, (2, len(LABEL_IDS)))

    def test_saved_model_cli_reports_per_language_and_pools_counts(self):
        features = Features({"text": Value("string"), "labels": Sequence(ClassLabel(names=LABEL_IDS))})
        datasets = {
            "en": DatasetDict({"test": Dataset.from_dict({"text": ["law", " "], "labels": [[0], [1]]}, features=features)}),
            "de": DatasetDict({"test": Dataset.from_dict({"text": ["trade"], "labels": [[1]]}, features=features)}),
        }

        def fake_tokenize(texts, **kwargs):
            return {"input_ids": [[1] if text == "law" else [2] for text in texts],
                    "attention_mask": [[1] for _ in texts]}

        def model(inputs, training):
            return np.array([labels(0) if row[0] == 1 else labels(2) for row in inputs["input_ids"]])

        metadata = {"padding": True, "max_length": 12, "truncation": True, "add_special_tokens": True}
        tokenizer = type("Tokenizer", (), {"pad": lambda self, inputs, **kwargs: inputs})()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report.json"
            args = ["evaluate.py", "--output", str(output)]
            with (
                patch("sys.argv", args),
                patch.object(evaluate, "LANGUAGES", ["en", "de"]),
                patch.object(evaluate, "load_classifier", return_value=(model, tokenizer, metadata)),
                patch.object(evaluate, "load_saved_dataset", side_effect=lambda language: datasets[language]),
                patch("utils.evaluation.text_tokenization", side_effect=fake_tokenize),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                evaluate.main()
            report = json.loads(output.read_text())
            self.assertEqual(report["split"], "test")
            self.assertEqual(report["overall"]["samples"], 2)
            self.assertEqual(report["overall"]["micro"]["f1"], 0.5)
            self.assertEqual(report["overall"]["accuracy"], 0.5)
            self.assertEqual(report["per_language"]["en"]["micro"]["f1"], 1)
            self.assertEqual(report["per_language"]["de"]["micro"]["f1"], 0)
            self.assertEqual(report["per_language"]["de"]["accuracy"], 0)
            self.assertEqual(report["per_language"]["de"]["errors"][1]["false_negatives"], 1)
            self.assertEqual(report["per_language"]["de"]["errors"][2]["false_positives"], 1)


if __name__ == "__main__":
    unittest.main()

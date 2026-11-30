import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import tensorflow as tf
from datasets import ClassLabel, Dataset, DatasetDict, Features, Sequence, Value
from streamlit.testing.v1 import AppTest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, TFAutoModel, XLMRobertaConfig, XLMRobertaModel

import train
from models.text_classifier import LABEL_IDS, LABEL_NAMES, build_classifier, load_classifier, predict_categories, predict_categories_batch, save_classifier
from utils import text_preprocessing
from utils.transfer_learning import freeze_encoder, get_encoder, unfreeze_top_encoder_layers

APP_PATH = Path(__file__).resolve().parent.parent / "app" / "real_time_dashboard.py"


def small_tokenizer():
    backend = Tokenizer(WordLevel(
        {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "law": 4, "trade": 5},
        unk_token="<unk>",
    ))
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="<unk>", pad_token="<pad>",
        bos_token="<s>", eos_token="</s>",
    )


def small_classifier():
    config = XLMRobertaConfig(
        vocab_size=6, hidden_size=8, num_hidden_layers=2,
        num_attention_heads=2, intermediate_size=16, max_position_embeddings=32,
        hidden_dropout_prob=0, attention_probs_dropout_prob=0,
    )
    return build_classifier(encoder=TFAutoModel.from_config(config))


def small_dataset():
    features = Features({
        "text": Value("string"),
        "labels": Sequence(ClassLabel(names=LABEL_IDS)),
    })
    data = Dataset.from_dict({
        "text": ["law trade", "law", "trade", "law trade"],
        "labels": [[0, 1], [1], [2], [0, 2]],
    }, features=features)
    return DatasetDict({"train": data, "validation": data.select(range(2))})


class TrainingPipelineTests(unittest.TestCase):
    def test_batched_predictions_call_model_once(self):
        tokenizer = small_tokenizer()
        metadata = {
            "label_names": LABEL_NAMES,
            "padding": True,
            "max_length": 12,
            "truncation": True,
            "add_special_tokens": True,
        }
        input_shapes = []

        def model(inputs, training):
            batch_shape = tuple(inputs["input_ids"].shape)
            input_shapes.append(batch_shape)
            probabilities = np.zeros((batch_shape[0], len(LABEL_NAMES)), dtype=np.float32)
            for index in range(batch_shape[0]):
                probabilities[index, index % 2] = 0.8 if index % 2 == 0 else 0.7
            return tf.convert_to_tensor(probabilities)

        results = predict_categories_batch(["law", "law trade"], model, tokenizer, metadata)

        self.assertEqual(input_shapes, [(2, 2)])
        self.assertLess(input_shapes[0][1], metadata["max_length"])
        self.assertAlmostEqual(results[0][LABEL_NAMES[0]], 0.8)
        self.assertAlmostEqual(results[1][LABEL_NAMES[1]], 0.7)
        self.assertEqual(predict_categories_batch([], model, tokenizer, metadata), [])
        self.assertEqual(input_shapes, [(2, 2)])

        chunked = predict_categories_batch(
            ["law", "trade", "law trade"], model, tokenizer, metadata, batch_size=2
        )
        self.assertEqual(input_shapes[1:], [(2, 1), (1, 2)])
        self.assertEqual(len(chunked), 3)
        with self.assertRaisesRegex(ValueError, "batch_size"):
            predict_categories_batch(["law"], model, tokenizer, metadata, batch_size=0)

    def test_load_safetensors_pretrained_encoder(self):
        config = XLMRobertaConfig(
            vocab_size=6, hidden_size=8, num_hidden_layers=2,
            num_attention_heads=2, intermediate_size=16, max_position_embeddings=32,
        )
        with tempfile.TemporaryDirectory() as directory:
            source = XLMRobertaModel(config)
            source.save_pretrained(directory)
            with patch("models.text_classifier.MODEL_NAME", directory):
                model = build_classifier()
            encoder = get_encoder(model)
            self.assertEqual(len(encoder.roberta.encoder.layer), 2)
            np.testing.assert_allclose(
                encoder.roberta.embeddings.weight.numpy(),
                source.embeddings.word_embeddings.weight.detach().numpy(),
            )
            source.eval()
            with torch.no_grad():
                expected = source(
                    input_ids=torch.tensor([[0, 4, 2]]),
                    attention_mask=torch.tensor([[1, 1, 1]]),
                ).last_hidden_state.numpy()
            actual = encoder(
                input_ids=np.array([[0, 4, 2]], dtype=np.int32),
                attention_mask=np.array([[1, 1, 1]], dtype=np.int32),
                training=False,
            ).last_hidden_state.numpy()
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)

    def test_selective_unfreezing(self):
        model = small_classifier()
        encoder = freeze_encoder(model)
        self.assertFalse(encoder.trainable_weights)
        layers = unfreeze_top_encoder_layers(model, 1)
        self.assertEqual(len(layers), 1)
        self.assertFalse(encoder.roberta.embeddings.trainable)
        self.assertEqual([layer.trainable for layer in encoder.roberta.encoder.layer], [False, True])
        self.assertTrue(encoder.trainable_weights)
        with self.assertRaises(ValueError):
            unfreeze_top_encoder_layers(model, 0)
        with self.assertRaises(ValueError):
            unfreeze_top_encoder_layers(model, 3)

    def test_batching_variable_length_inputs_and_multilabel_targets(self):
        tokenizer = small_tokenizer()
        dataset = small_dataset()["train"].map(
            lambda batch: tokenizer(batch["text"]), batched=True
        )
        batches = train.make_tf_dataset(dataset, tokenizer, batch_size=3)
        inputs, labels = next(iter(batches))
        np.testing.assert_array_equal(inputs["input_ids"].numpy(), [[4, 5], [4, 1], [5, 1]])
        np.testing.assert_array_equal(inputs["attention_mask"].numpy(), [[1, 1], [1, 0], [1, 0]])
        np.testing.assert_array_equal(labels.numpy()[:, :3], [[1, 1, 0], [0, 1, 0], [0, 0, 1]])
        self.assertEqual(labels.shape, (3, 21))
        self.assertEqual(len(batches), 2)

    def test_train_save_reload_and_predict(self):
        tokenizer = small_tokenizer()
        model = small_classifier()
        encoder = get_encoder(model)
        fit = model.fit
        snapshots = []
        original_tokenization = text_preprocessing.text_tokenization

        def short_tokenization(text, padding=None):
            return original_tokenization(text, padding="max_length", tokenizer=tokenizer, max_length=12)

        def capture_fit(*args, **kwargs):
            before = [weight.numpy().copy() for weight in encoder.weights]
            result = fit(*args, **kwargs)
            after = [weight.numpy().copy() for weight in encoder.weights]
            snapshots.append((before, after))
            return result

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "classifier"
            args = ["train.py", "--output", str(output), "--batch-size", "2", "--unfreeze-last-n", "1"]
            with (
                patch.object(sys, "argv", args),
                patch.object(train, "load_saved_dataset", return_value=small_dataset()),
                patch.object(train, "get_tokenizer", return_value=tokenizer),
                patch.object(train, "build_classifier", return_value=model),
                patch.object(text_preprocessing, "text_tokenization", side_effect=short_tokenization),
                patch("models.text_classifier.MAX_LENGTH", 12),
                patch.object(model, "fit", side_effect=capture_fit),
            ):
                train.main()
            self.assertTrue(all(np.array_equal(a, b) for a, b in zip(*snapshots[0])))
            self.assertTrue(any(not np.array_equal(a, b) for a, b in zip(*snapshots[1])))
            loaded, restored_tokenizer, metadata = load_classifier(output)
            before = predict_categories("law trade", model, tokenizer, metadata)
            after = predict_categories("law trade", loaded, restored_tokenizer, metadata)
            self.assertEqual(list(after), LABEL_NAMES)
            np.testing.assert_allclose(list(before.values()), list(after.values()), rtol=1e-5, atol=1e-6)
            self.assertEqual(len(get_encoder(loaded).roberta.encoder.layer), 2)

            tagging = {"tags": ["law"], "entities": [], "contexts": []}
            with (
                patch.dict("os.environ", {"CLASSIFIER_PATH": str(output)}),
                patch("models.tagger.tag_document", return_value=tagging),
            ):
                app = AppTest.from_file(str(APP_PATH)).run()
                app.text_area[0].input("law trade")
                app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertEqual(int(app.metric[0].value), sum(score > 0.5 for score in after.values()))
            self.assertEqual(app.metric[2].value, "en")

    def test_dashboard_reports_missing_model(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict("os.environ", {"CLASSIFIER_PATH": directory}):
                app = AppTest.from_file(str(APP_PATH)).run()
                app.text_area[0].input("law")
                app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertIn("No trained classifier found", app.error[0].value)

    def test_existing_hdf5_model_still_loads(self):
        model = small_classifier()
        tokenizer = small_tokenizer()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "classifier"
            save_classifier(model, tokenizer, output)
            model.save_weights(str(output / "classifier.weights.h5"))
            metadata_file = output / "metadata.json"
            metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
            del metadata["weights_format"]
            metadata["max_length"] = 12
            metadata_file.write_text(json.dumps(metadata), encoding="utf-8")
            loaded, restored_tokenizer, metadata = load_classifier(output)
            before = predict_categories("law trade", model, tokenizer, metadata)
            after = predict_categories("law trade", loaded, restored_tokenizer, metadata)
            np.testing.assert_allclose(list(before.values()), list(after.values()), rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()

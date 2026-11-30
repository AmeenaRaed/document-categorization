import csv
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from utils.batch_processing import process_csv_upload


ROOT = Path(__file__).resolve().parent.parent


class BatchProcessingTests(unittest.TestCase):
    def test_csv_is_processed_in_chunks_and_blank_text_is_reported(self):
        uploaded_file = io.StringIO(
            "document_id,text\nfirst,law\nblank,  \nthird,trade\n"
        )
        classifier_batches = []
        tagger_batches = []

        def predict(texts, *args, **kwargs):
            classifier_batches.append(list(texts))
            return [{"Law": 0.8} for _ in texts]

        def tag(texts, language, batch_size):
            tagger_batches.append(list(texts))
            return [{"language": "en", "tags": ["legal"]} for _ in texts]

        with (
            patch("utils.batch_processing.predict_categories_batch", side_effect=predict),
            patch("utils.batch_processing.tag_documents_batch", side_effect=tag),
        ):
            result = process_csv_upload(
                uploaded_file, object(), object(), {}, "auto", 0.5, batch_size=1
            )

        self.assertEqual(classifier_batches, [["law"], ["trade"]])
        self.assertEqual(tagger_batches, [["law"], ["trade"]])
        self.assertEqual((result["total"], result["processed"], result["skipped"]), (3, 2, 1))
        self.assertEqual(result["categories"], {"Law": 2})
        self.assertEqual(result["tags"], {"legal": 2})
        rows = list(csv.DictReader(io.StringIO(result["csv"])))
        self.assertEqual([row["document_id"] for row in rows], ["first", "blank", "third"])
        self.assertEqual(rows[1]["status"], "Skipped: empty text")

    def test_csv_requires_text_column(self):
        with self.assertRaisesRegex(ValueError, "text"):
            process_csv_upload(
                io.StringIO("id\n1\n"), object(), object(), {}, "en", 0.5, batch_size=2
            )

    def test_dashboard_sample_documents_and_batch(self):
        tagging = {"language": "en", "tags": ["sample"], "entities": [], "contexts": []}
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)
            (model_dir / "metadata.json").write_text("{}")
            (model_dir / "classifier.index").touch()
            with (
                patch.dict("os.environ", {"CLASSIFIER_PATH": directory}),
                patch("models.text_classifier.load_classifier", return_value=(object(), object(), {})),
                patch("models.text_classifier.predict_categories", return_value={"Law": 0.8}) as predict,
                patch("models.tagger.detect_language", return_value="en"),
                patch("models.tagger.tag_document", return_value=tagging),
                patch("utils.batch_processing.predict_categories_batch",
                      side_effect=lambda texts, *args, **kwargs: [{"Law": 0.8} for _ in texts]),
                patch("utils.batch_processing.tag_documents_batch",
                      side_effect=lambda texts, *args, **kwargs: [tagging for _ in texts]),
            ):
                app = AppTest.from_file(str(ROOT / "app" / "real_time_dashboard.py")).run()
                app.text_area[0].input("Manual document")
                for label, filename in (
                    ("Renewable energy", "renewable_energy.txt"),
                    ("Working conditions", "working_conditions.txt"),
                ):
                    app.selectbox[1].select(label)
                    app.button[0].click().run()
                    self.assertFalse(app.exception)
                    self.assertEqual(
                        predict.call_args.args[0],
                        (ROOT / "data" / "samples" / filename).read_text(encoding="utf-8"),
                    )

                app.checkbox[0].check()
                app.button[0].click().run()
                self.assertFalse(app.exception)
                self.assertEqual(app.session_state["batch_result"]["processed"], 4)
                rows = list(csv.DictReader(io.StringIO(app.session_state["batch_result"]["csv"])))
                self.assertEqual([row["document_id"] for row in rows],
                                 ["energy", "employment", "trade", "environment"])
                self.assertEqual(predict.call_count, 2)

                app.checkbox[0].uncheck()
                app.selectbox[1].select("None")
                app.button[0].click().run()
                self.assertFalse(app.exception)
                self.assertEqual(predict.call_args.args[0], "Manual document")


if __name__ == "__main__":
    unittest.main()

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import models.tagger as tagger


class TaggerTests(unittest.TestCase):
    def test_language_detection_handles_punctuation_and_accented_markers(self):
        self.assertEqual(tagger.detect_language("Die, Verordnung gilt für die Universität."), "de")
        self.assertEqual(tagger.detect_language("Le règlement protège l'hôpital."), "fr")
        self.assertEqual(tagger.detect_language("The court issued a law."), "en")

    def test_language_specific_context_tags_match_accented_text(self):
        texts = {
            "en": ("The law concerns the hospital.", {"legal", "health"}),
            "de": ("Das Gericht erlässt die Verordnung für die Universität.", {"recht", "bildung"}),
            "fr": ("Le règlement protège l'hôpital.", {"juridique", "sante"}),
        }

        class FakePipeline:
            def pipe(self, values, batch_size):
                for value in values:
                    yield SimpleNamespace(ents=(), noun_chunks=(), sents=())

        with patch.dict(tagger.models, clear=True), patch.object(
            tagger.spacy, "load", return_value=FakePipeline()
        ):
            for language, (text, expected_tags) in texts.items():
                with self.subTest(language=language):
                    result = tagger.tag_document(text, language)
                    self.assertEqual(result["language"], language)
                    self.assertTrue(expected_tags.issubset(result["tags"]))

    def test_batch_tagging_detects_languages_and_keeps_input_order(self):
        class FakePipeline:
            def pipe(self, values, batch_size):
                for _value in values:
                    yield SimpleNamespace(ents=(), noun_chunks=(), sents=())

        with patch.dict(tagger.models, clear=True), patch.object(
            tagger.spacy, "load", return_value=FakePipeline()
        ):
            results = tagger.tag_documents_batch(
                ["Le règlement protège l'hôpital.", "Die Verordnung gilt."],
                language="auto",
                batch_size=1,
            )
        self.assertEqual([result["language"] for result in results], ["fr", "de"])


if __name__ == "__main__":
    unittest.main()

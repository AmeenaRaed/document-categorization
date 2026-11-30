import csv
import io
from collections import Counter

import pandas as pd

from models.tagger import tag_documents_batch
from models.text_classifier import predict_categories_batch


def process_csv_upload(uploaded_file, model, tokenizer, metadata, language, threshold, batch_size):
    if batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1.")

    uploaded_file.seek(0)
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(["document_id", "language", "categories", "tags", "confidence", "status"])
    category_counts, tag_counts, language_counts = Counter(), Counter(), Counter()
    total_documents = processed_documents = 0

    for frame in pd.read_csv(uploaded_file, chunksize=batch_size):
        if "text" not in frame.columns:
            raise ValueError("The CSV must include a 'text' column.")
        texts = ["" if pd.isna(value) else str(value) for value in frame["text"]]
        valid_indices = [index for index, value in enumerate(texts) if value.strip()]
        valid_texts = [texts[index] for index in valid_indices]
        if valid_texts:
            scores = predict_categories_batch(
                valid_texts, model, tokenizer, metadata, batch_size=batch_size
            )
            tags = tag_documents_batch(valid_texts, language, batch_size=batch_size)
        else:
            scores, tags = [], []
        results_by_index = dict(zip(valid_indices, zip(scores, tags)))

        for index, _text_value in enumerate(texts):
            total_documents += 1
            row = frame.iloc[index]
            document_id = row.get("document_id")
            if document_id is None or pd.isna(document_id):
                document_id = total_documents
            if index not in results_by_index:
                writer.writerow([document_id, "", "", "", "", "Skipped: empty text"])
                continue

            category_scores, tagging = results_by_index[index]
            selected_categories = [
                name for name, score in category_scores.items() if score > threshold
            ]
            language_counts[tagging["language"]] += 1
            category_counts.update(selected_categories)
            tag_counts.update(tagging["tags"])
            processed_documents += 1
            writer.writerow([
                document_id,
                tagging["language"],
                "; ".join(selected_categories),
                "; ".join(tagging["tags"]),
                max(category_scores.values()),
                "Processed",
            ])

    return {
        "total": total_documents,
        "processed": processed_documents,
        "skipped": total_documents - processed_documents,
        "categories": dict(category_counts),
        "tags": dict(tag_counts),
        "languages": dict(language_counts),
        "csv": output.getvalue(),
    }

import numpy as np

from models.text_classifier import LABEL_IDS, LABEL_NAMES, encode_labels
from utils.text_preprocessing import text_normalization, text_tokenization

#todo: accuracy check (currently always 0)
class ClassificationMetrics:
    def __init__(self):
        self.true_positive = np.zeros(len(LABEL_IDS), dtype=np.int64)
        self.false_positive = np.zeros(len(LABEL_IDS), dtype=np.int64)
        self.false_negative = np.zeros(len(LABEL_IDS), dtype=np.int64)
        self.samples = 0
        self.exact_matches = 0

    def update(self, labels, probabilities, threshold):
        labels = np.asarray(labels)
        probabilities = np.asarray(probabilities)
        if labels.ndim != 2 or labels.shape != probabilities.shape or labels.shape[1] != len(LABEL_IDS):
            raise ValueError("Classification labels and predictions must have shape (samples, number of labels).")
        if not np.all((labels == 0) | (labels == 1)):
            raise ValueError("Classification labels must be binary.")
        if not np.all(np.isfinite(probabilities)) or np.any((probabilities < 0) | (probabilities > 1)):
            raise ValueError("Classification predictions must be finite probabilities between 0 and 1.")
        actual = labels.astype(bool)
        predicted = probabilities > threshold
        self.true_positive += np.sum(actual & predicted, axis=0)
        self.false_positive += np.sum(~actual & predicted, axis=0)
        self.false_negative += np.sum(actual & ~predicted, axis=0)
        self.samples += len(labels)
        self.exact_matches += int(np.sum(np.all(actual == predicted, axis=1)))

    def merge(self, other):
        self.true_positive += other.true_positive
        self.false_positive += other.false_positive
        self.false_negative += other.false_negative
        self.samples += other.samples
        self.exact_matches += other.exact_matches

    def result(self):
        if not self.samples:
            raise ValueError("Cannot evaluate an empty dataset.")
        tp, fp, fn = self.true_positive, self.false_positive, self.false_negative

        def scores(tp, fp, fn):
            precision = np.divide(tp, tp + fp, out=np.zeros_like(tp, dtype=float), where=(tp + fp) != 0)
            recall = np.divide(tp, tp + fn, out=np.zeros_like(tp, dtype=float), where=(tp + fn) != 0)
            f1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros_like(tp, dtype=float), where=(2 * tp + fp + fn) != 0)
            return {"precision": float(np.mean(precision)), "recall": float(np.mean(recall)), "f1": float(np.mean(f1))}

        return {
            "samples": self.samples,
            "accuracy": self.exact_matches / self.samples,
            "micro": scores(np.sum(tp), np.sum(fp), np.sum(fn)),
            "macro": scores(tp, fp, fn),
            "errors": [
                {"category": name, "false_positives": int(fp[index]), "false_negatives": int(fn[index])}
                for index, name in enumerate(LABEL_NAMES)
            ],
        }


def evaluate_batches(model, batches, threshold=0.5):
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")
    metrics = ClassificationMetrics()
    for inputs, labels in batches:
        probabilities = model(inputs, training=False)
        metrics.update(labels, probabilities, threshold)
    if not metrics.samples:
        raise ValueError("Cannot evaluate an empty dataset.")
    return metrics


def dataset_batches(dataset, tokenizer, metadata, batch_size):
    for start in range(0, len(dataset), batch_size):
        batch = dataset[start:start + batch_size]
        texts = [text_normalization(text) for text in batch["text"]]
        valid = [(text, labels) for text, labels in zip(texts, batch["labels"]) if text]
        if not valid:
            continue
        inputs = text_tokenization(
            [text for text, _ in valid],
            tokenizer=tokenizer,
            padding=metadata["padding"],
            max_length=metadata["max_length"],
            truncation=metadata["truncation"],
            add_special_tokens=metadata["add_special_tokens"],
        )
        inputs = tokenizer.pad(inputs, padding=True, return_tensors="np")
        inputs = {key: np.asarray(inputs[key], dtype=np.int32) for key in ("input_ids", "attention_mask")}
        labels = np.asarray([encode_labels(labels) for _, labels in valid])
        yield inputs, labels

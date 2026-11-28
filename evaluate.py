import argparse
import json
from pathlib import Path
from models.text_classifier import DEFAULT_MODEL_DIR, LABEL_IDS, load_classifier
from utils.config import LANGUAGES
from utils.data_loader import load_saved_dataset
from utils.evaluation import ClassificationMetrics, dataset_batches, evaluate_batches

def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number

def threshold_value(value):
    number = float(value)
    if not 0 <= number <= 1:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return number

def main():
    parser = argparse.ArgumentParser(description="Evaluate a saved multi-label classifier.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--language", choices=[*LANGUAGES, "all"], default="all")
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--batch-size", type=positive_int, default=8)
    parser.add_argument("--max-samples", type=positive_int, help="Limit examples per language, before empty texts are removed.")
    parser.add_argument("--threshold", type=threshold_value, default=0.5)
    parser.add_argument("--output", type=Path, help="Write the JSON report to this file.")
    args = parser.parse_args()

    model, tokenizer, metadata = load_classifier(args.model)
    languages = LANGUAGES if args.language == "all" else [args.language]
    overall = ClassificationMetrics()
    per_language = {}
    for language in languages:
        dataset = load_saved_dataset(language)
        if args.split not in dataset:
            raise ValueError(f"Dataset for {language} has no {args.split} split.")
        split = dataset[args.split]
        if split.features["labels"].feature.names != LABEL_IDS:
            raise ValueError(f"Label order in {language} {args.split} does not match the classifier.")
        if args.max_samples:
            split = split.select(range(min(args.max_samples, len(split))))
        metrics = evaluate_batches(model, dataset_batches(split, tokenizer, metadata, args.batch_size), args.threshold)
        per_language[language] = metrics.result()
        overall.merge(metrics)

    report = {
        "model": str(args.model),
        "split": args.split,
        "threshold": args.threshold,
        "max_samples_per_language": args.max_samples,
        "overall": overall.result(),
        "per_language": per_language,
    }
    rendered = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()

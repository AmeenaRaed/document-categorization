import argparse
from pathlib import Path

from transformers import DataCollatorWithPadding

from models.text_classifier import LABEL_IDS, build_classifier, encode_labels, DEFAULT_MODEL_DIR, save_classifier
from utils.config import LANGUAGES
from utils.data_loader import load_saved_dataset, combine_datasets
from utils.evaluation import evaluate_batches
from utils.text_preprocessing import get_tokenizer, preprocess_dataset
from utils.transfer_learning import fine_tune_model
import json

#Convert Hugging Face dataset to TensorFlow dataset for training and validation
def make_tf_dataset(dataset, tokenizer, batch_size, shuffle=False):
    if not len(dataset):
        raise ValueError("A training or validation split is empty after preprocessing.")

    dataset = dataset.map(
        lambda batch: {
            "input_ids": batch["input_ids"],
            "attention_mask": batch["attention_mask"],
            "labels": [encode_labels(labels) for labels in batch["labels"]],
        },
        batched=True,
        remove_columns=dataset.column_names,
    )
    return dataset.to_tf_dataset(
        columns=["input_ids", "attention_mask"],
        label_cols="labels",
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=DataCollatorWithPadding(tokenizer, return_tensors="tf"),
    )


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number

def main():
    parser = argparse.ArgumentParser(description="Train the multi-label document classifier.")
    parser.add_argument("--language", choices=[*LANGUAGES, "all"], default="all", help="Language to train on, or 'all' for multilingual training.")
    parser.add_argument("--batch-size", type=positive_int, default=8)
    parser.add_argument("--head-epochs", type=positive_int, default=1)
    parser.add_argument("--fine-tune-epochs", type=positive_int, default=1)
    parser.add_argument("--unfreeze-last-n", type=positive_int, default=4)
    parser.add_argument("--max-train-samples", type=positive_int)
    parser.add_argument("--max-validation-samples", type=positive_int)
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL_DIR)
    args = parser.parse_args()

    if args.output.exists():
        if not args.output.is_dir():
            parser.error(f"output path is not a directory: {args.output}")
        if any(args.output.iterdir()):
            parser.error(f"output directory is not empty: {args.output}")
    if args.language == "all":
        dataset = combine_datasets(LANGUAGES)
    else:
        dataset = load_saved_dataset(args.language)
    for split in ("train", "validation"):
        if split not in dataset:
            raise ValueError(f"Dataset has no {split} split.")
        if dataset[split].features["labels"].feature.names != LABEL_IDS:
            raise ValueError(f"Label order in the {split} split does not match the classifier.")

    tokenizer = get_tokenizer()

    splits = {}
    for name, limit in (("train", args.max_train_samples), ("validation", args.max_validation_samples)):
        split = dataset[name]
        if limit:
            split = split.select(range(min(limit, len(split))))
        split = preprocess_dataset(split)
        splits[name] = make_tf_dataset(split, tokenizer, args.batch_size, shuffle=name == "train")

    model = build_classifier()
    history = fine_tune_model(
        model, splits["train"], splits["validation"],
        head_epochs=args.head_epochs,
        fine_tune_epochs=args.fine_tune_epochs,
        unfreeze_last_n=args.unfreeze_last_n,
    )
    save_classifier(model, tokenizer, args.output)
    print(f"Saved classifier to {args.output} (unfroze {history['unfrozen_layers']} encoder layers).")

    performance_metrics = {
        "split": "validation",
        "threshold": 0.5,
        "language": args.language,
        "max_validation_samples": args.max_validation_samples,
        "overall": evaluate_batches(model, splits["validation"]).result(),
    }
    with open(args.output / "performance_metrics.json", "w", encoding="utf-8") as f:
        json.dump(performance_metrics, f, indent=2)
    print(json.dumps(performance_metrics, indent=2))

if __name__ == "__main__":
    main()

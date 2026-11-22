from datasets import load_dataset
from pathlib import Path
import yaml

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"

with CONFIG_PATH.open("r", encoding="utf-8") as file:
    config = yaml.safe_load(file) or {}

dataset_config = config.get("dataset", {})

DATASET_NAME = dataset_config.get("name", "multieurlex")
LANGUAGES = dataset_config.get("languages", ["en"])

for language in LANGUAGES:

    dataset = load_dataset(
        "nlpaueb/multi_eurlex",
        language,
        trust_remote_code=True
    )

    save_path = Path("data/raw_documents") / f"multieurlex_{language}"

    dataset.save_to_disk(str(save_path))

    print(f"Saved {language} dataset to {save_path}")
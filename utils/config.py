import yaml
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"

with CONFIG_PATH.open("r", encoding="utf-8") as file:
    config = yaml.safe_load(file) or {}

dataset_config = config.get("dataset", {})
DATASET_NAME = dataset_config.get("name", "multieurlex")
LANGUAGES = dataset_config.get("languages", ["en"])

tokenization_config = config.get("tokenization", {})
MODEL_NAME = (
    tokenization_config.get("model_name")
    or config.get("model", {}).get("name")
    or "xlm-roberta-base"
)
MAX_LENGTH = int(tokenization_config.get("max_length", 512))
TRUNCATION = bool(tokenization_config.get("truncation", True))
PADDING = tokenization_config.get("padding", False)
ADD_SPECIAL_TOKENS = bool(tokenization_config.get("add_special_tokens", True))
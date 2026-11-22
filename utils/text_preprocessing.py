import re
import unicodedata
from pathlib import Path
import yaml
from transformers import AutoTokenizer

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"

with CONFIG_PATH.open("r", encoding="utf-8") as file:
    config = yaml.safe_load(file) or {}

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

def text_normalization(text):
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)

    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\r\n?|\n", " ", text) #line breaks
    text = " ".join(text.split())
    return text.strip()

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
# XLM-RoBERTa
def text_tokenization(text):
    if isinstance(text, str) or text is None:
        texts = text_normalization(text)
    else:
        texts = [text_normalization(item) for item in text]

    return tokenizer(
        texts,
        max_length=MAX_LENGTH,
        padding=PADDING, #Extend shorter docs
        truncation=TRUNCATION ,
        add_special_tokens=ADD_SPECIAL_TOKENS, #To identify sequence boundaries
    )

def preprocess_dataset(dataset):
    dataset = dataset.map(
        lambda examples: {
            "text": [
                text_normalization(text)
                for text in examples["text"]
            ]
        },
        batched=True
    )

    # Remove empty documents
    dataset = dataset.filter(
        lambda example: bool(example["text"])
    )

    # Tokenize text
    dataset = dataset.map(
        lambda examples: text_tokenization(examples["text"]),
        batched=True
    )

    return dataset
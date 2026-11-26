import re
import unicodedata
from functools import lru_cache
from transformers import AutoTokenizer
from utils.config import MODEL_NAME, MAX_LENGTH, TRUNCATION, PADDING, ADD_SPECIAL_TOKENS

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

@lru_cache(maxsize=1)
def get_tokenizer():
    return AutoTokenizer.from_pretrained(MODEL_NAME)


# XLM-RoBERTa
def text_tokenization(text, padding=None, tokenizer=None, max_length=MAX_LENGTH, truncation=TRUNCATION, add_special_tokens=ADD_SPECIAL_TOKENS):
    if isinstance(text, str) or text is None:
        texts = [text_normalization(text)]
    else:
        texts = [text_normalization(item) for item in text]

    padding = PADDING if padding is None else padding

    tokenizer = get_tokenizer() if tokenizer is None else tokenizer
    return tokenizer(
        texts,
        max_length=max_length,
        padding=padding,
        truncation=truncation,
        add_special_tokens=add_special_tokens,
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
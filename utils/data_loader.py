from datasets import load_dataset, load_from_disk
from pathlib import Path
from utils.config import DATASET_NAME, LANGUAGES

RAW_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "raw_documents"

def download_dataset(language):
    dataset = load_dataset(
        "nlpaueb/multi_eurlex",
        language,
        trust_remote_code=True
    )
    save_path = RAW_DATA_PATH / f"{DATASET_NAME}_{language}"
    dataset.save_to_disk(str(save_path))
    return dataset


def load_saved_dataset(language):
    save_path = RAW_DATA_PATH / f"{DATASET_NAME}_{language}"
    return load_from_disk(str(save_path))


if __name__ == "__main__":
    for language in LANGUAGES:
        download_dataset(language)
        print(f"Saved {language} dataset")
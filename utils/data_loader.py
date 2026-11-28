from datasets import  load_dataset, load_from_disk, DatasetDict, concatenate_datasets
from pathlib import Path
from utils.config import DATASET_NAME, LANGUAGES
from tempfile import TemporaryDirectory
import errno
import hashlib
import json

RAW_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "raw_documents"

def download_dataset(language):
    dataset = load_dataset(
        f"nlpaueb/{DATASET_NAME}",
        language,
        trust_remote_code=True
    )
    save_path = RAW_DATA_PATH / f"{DATASET_NAME}_{language}"
    dataset.save_to_disk(str(save_path))
    return dataset

def load_saved_dataset(language):
    save_path = RAW_DATA_PATH / f"{DATASET_NAME}_{language}"
    return load_from_disk(str(save_path))

def combine_datasets(languages):
    languages = list(languages)
    if not languages:
        raise ValueError("At least one language is required.")

    datasets = [load_saved_dataset(language) for language in languages]
    if any(not isinstance(dataset, DatasetDict) for dataset in datasets):
        raise ValueError("Each language dataset must contain named splits.")

    splits = list(datasets[0])
    if not splits or any(set(dataset) != set(splits) for dataset in datasets[1:]):
        raise ValueError("Language datasets must have the same non-empty set of splits.")

    sources = []
    for language, dataset in zip(languages, datasets):
        source_splits = {}
        for split, data in dataset.items():
            files = []
            for entry in data.cache_files:
                path = Path(entry["filename"])
                stat = path.stat()
                files.append([str(path.resolve()), stat.st_size, stat.st_mtime_ns])
            source_splits[split] = {"fingerprint": data._fingerprint, "files": files}
        sources.append({"language": language, "splits": source_splits})

    cache_key = hashlib.sha256(
        json.dumps({"dataset": DATASET_NAME, "sources": sources}, sort_keys=True).encode("utf-8")
    ).hexdigest()
    cache_root = RAW_DATA_PATH / "combined"
    cache_path = cache_root / cache_key
    if cache_path.exists():
        return load_from_disk(str(cache_path))

    combined_dataset = DatasetDict({
        split: concatenate_datasets([dataset[split] for dataset in datasets])
        for split in splits
    })
    cache_root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache_root) as temporary_dir:
        temporary_path = Path(temporary_dir) / "dataset"
        combined_dataset.save_to_disk(str(temporary_path))
        try:
            temporary_path.rename(cache_path)
        except OSError as error:
            if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            return load_from_disk(str(cache_path))
    return combined_dataset

if __name__ == "__main__":
    for language in LANGUAGES:
        download_dataset(language)
        print(f"Saved {language} dataset")
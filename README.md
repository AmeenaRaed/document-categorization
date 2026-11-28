# Document Categorization and Tagging System
A prototype for classifying multilingual legal documents into 21 categories and extracting tags. It supports English, German, and French through a TensorFlow/XLM-RoBERTa classifier, spaCy-based tagging, and a Streamlit interface.

## Setup and quick start
Run commands from the repository root. `requirements.txt` pins the Python dependencies and includes the English, German, and French spaCy models. Install them in a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

In Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`. Dependency installation and first-time dataset/model downloads require network access.

If the language datasets are not already saved under `data/raw_documents/`, download the configured MultiEURLEX datasets:

```bash
python utils/data_loader.py
```

Train the multilingual classifier, evaluate it on the test split, then launch the dashboard:

```bash
python train.py --language all
python evaluate.py --split test --output evaluation.json
streamlit run app/real_time_dashboard.py
```

Training and the dashboard default to `data/trained_classifier`. The output directory must be empty or not exist. See the sections below for single-language training, evaluation options, and dashboard configuration.

## Overall approach

The configured MultiEURLEX English, German, and French splits are loaded separately and concatenated for multilingual training. Text is Unicode-normalized, markup and excess whitespace are removed, and empty documents are discarded. XLM-RoBERTa tokenizes documents with a configured maximum length of 512 tokens.

The classifier uses a pretrained XLM-RoBERTa encoder with a 21-output sigmoid head for multi-label prediction. Training first freezes the encoder to train the head, then fine-tunes the top encoder layers. The dashboard selects categories whose probability exceeds the chosen threshold (0.5 by default).

Tagging is a separate spaCy pipeline. It combines named entities, noun phrases, and keyword-based context tags. In automatic language mode, a simple marker-word heuristic detects German or French and otherwise defaults to English; the dashboard also allows the language to be selected manually.

## Training languages

Run `python train.py --language all` to train on all languages listed in `config.yaml`; this is also the default. Use `--language en`, `--language de`, or `--language fr` to train on a single language. The combined train, validation, and test splits are saved under `data/raw_documents/combined/` and reused when the source datasets are unchanged. Changing the configured languages or saved source datasets creates a new cache; old cache directories can be removed to reclaim disk space.

The sample-limit options select the first examples in each combined split, ordered by the languages in `config.yaml`; small limits may therefore exclude later languages.

The output directory must be empty or not yet exist; training will not overwrite existing files. Choose a new path with `--output` if you want to preserve an existing model.

## Classification evaluation

Training saves overall validation precision, recall and F1 to `performance_metrics.json` in the model directory. For an existing model, run `python evaluate.py --split test --output evaluation.json` to report these metrics overall and for each configured language. Use `--split validation` or `--language en` to select a split or language. `--max-samples 100` limits the first 100 examples **per language** for a quicker, non-representative check.

Scores use a probability threshold of 0.5 (strictly greater, as in the dashboard), configurable with `--threshold`. Micro scores pool all label decisions; macro scores average across all 21 labels, assigning zero when a score is undefined. Empty texts are excluded. Test metrics use the test split and do not measure tag quality; tagging evaluation is deferred until labeled tag data is available.

## Dashboard monitoring

Start the dashboard with `streamlit run app/real_time_dashboard.py`. Its category and tag counts, trends, language distribution, latency, throughput and confidence are calculated from documents analyzed in the current browser session and reset when the session ends. The session history contains predicted tags and categories, but not document text.

The dashboard reads `evaluation.json` from the project root, or the model's `performance_metrics.json` if the former is absent. Set `EVALUATION_REPORT` to use another report and `CLASSIFIER_PATH` to choose a model. Run `python evaluate.py --split test --output evaluation.json` to generate per-language metrics and false-positive/false-negative category counts. Reports made before these metrics were added must be regenerated to display them. Accuracy is exact-match accuracy: all predicted labels must match the reference labels. Live predictions have no ground truth and are not treated as accuracy. Evaluation reports record their split, threshold and sample limit; these may differ from the live dashboard settings.
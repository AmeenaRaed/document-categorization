import sys
import time
import os
import json
import io
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "data" / "samples"
sys.path.insert(0, str(ROOT))

from models.tagger import detect_language, tag_document
from models.text_classifier import DEFAULT_MODEL_DIR, load_classifier, predict_categories
from utils.batch_processing import process_csv_upload

@st.cache_resource
def cached_classifier(model_dir, metadata_mtime, weights_mtime):
    return load_classifier(model_dir)

st.set_page_config(page_title="Document Categorization", layout="wide")
st.title("Document Categorization and Tagging")

if "history" not in st.session_state:
    st.session_state.history = []

language_choice = st.selectbox("Language", ["auto", "en", "de", "fr"])
threshold = st.slider("Category probability threshold", 0.0, 1.0, 0.5, 0.05)
text = st.text_area("Document text", height=240)
uploaded_file = st.file_uploader("Or upload a text document", type=["txt"])
sample_document = st.selectbox(
    "Or choose a sample document",
    ["None", "Renewable energy", "Working conditions"],
)
batch_file = st.file_uploader(
    "Or upload a CSV for batch processing (requires a 'text' column)",
    type=["csv"],
)
use_sample_batch = st.checkbox("Use sample batch CSV")
st.caption(
    "Batch input takes priority over single documents. Uploaded files take priority "
    "over samples; a selected sample document takes priority over entered text."
)
batch_size = int(st.number_input("Documents per batch", min_value=1, max_value=128, value=32))

if uploaded_file:
    text = uploaded_file.getvalue().decode("utf-8")
elif sample_document != "None":
    sample_path = SAMPLES / {
        "Renewable energy": "renewable_energy.txt",
        "Working conditions": "working_conditions.txt",
    }[sample_document]
    try:
        text = sample_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        st.error(f"Cannot read sample document: {error}")
        st.stop()
    with st.expander("Preview sample document"):
        st.write(text)

if batch_file is None and use_sample_batch:
    try:
        batch_file = io.BytesIO((SAMPLES / "batch_documents.csv").read_bytes())
    except OSError as error:
        st.error(f"Cannot read sample batch CSV: {error}")
        st.stop()

if st.button("Analyze document(s)", type="primary"):
    if batch_file is None and not text.strip():
        st.error("Enter or upload a non-empty document.")
        st.stop()

    model_dir = Path(os.environ.get("CLASSIFIER_PATH", DEFAULT_MODEL_DIR))
    metadata_file = model_dir / "metadata.json"
    weights_file = model_dir / "classifier.index"
    if not weights_file.is_file():
        weights_file = model_dir / "classifier.weights.h5"
    if not metadata_file.is_file() or not weights_file.is_file():
        st.error(f"No trained classifier found in {model_dir}. Run `python train.py` first.")
        st.stop()

    start = time.perf_counter()
    model, tokenizer, metadata = cached_classifier(
        str(model_dir), metadata_file.stat().st_mtime_ns, weights_file.stat().st_mtime_ns
    )
    if batch_file is not None:
        try:
            batch_start = time.perf_counter()
            batch_result = process_csv_upload(
                batch_file, model, tokenizer, metadata, language_choice, threshold, batch_size
            )
        except (ValueError, pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as error:
            st.error(f"Cannot process batch CSV: {error}")
            st.stop()
        batch_result["elapsed"] = time.perf_counter() - batch_start
        st.session_state.batch_result = batch_result
        st.session_state.pop("result", None)
    else:
        detected_language = detect_language(text) if language_choice == "auto" else language_choice
        category_scores = predict_categories(text, model, tokenizer, metadata)
        categories = [(name, score) for name, score in category_scores.items() if score > threshold]
        tagging_result = tag_document(text, detected_language)
        elapsed = time.perf_counter() - start
        st.session_state.result = {
            "language": detected_language,
            "scores": category_scores,
            "categories": categories,
            "tagging": tagging_result,
            "elapsed": elapsed,
        }
        st.session_state.history.append({
            "time": datetime.now(),
            "language": detected_language,
            "categories": [name for name, _ in categories],
            "tags": tagging_result["tags"],
            "confidence": max(category_scores.values()),
            "elapsed": elapsed,
        })
        st.session_state.pop("batch_result", None)

if "batch_result" in st.session_state:
    batch_result = st.session_state.batch_result
    st.header("Batch results")
    total_time = batch_result["elapsed"]
    columns = st.columns(4)
    columns[0].metric("Documents", batch_result["total"])
    columns[1].metric("Processed", batch_result["processed"])
    columns[2].metric("Skipped empty", batch_result["skipped"])
    columns[3].metric(
        "Throughput",
        f"{batch_result['processed'] / total_time:.2f} documents/s" if total_time > 0 else "N/A",
    )
    st.caption(f"Batch latency: {total_time * 1000:.1f} ms total.")
    st.download_button(
        "Download batch results CSV",
        data=batch_result["csv"].encode("utf-8"),
        file_name="document_results.csv",
        mime="text/csv",
    )
    for values, title in (
        (batch_result["languages"], "Language counts"),
        (batch_result["categories"], "Category counts"),
        (batch_result["tags"], "Tag counts"),
    ):
        st.subheader(title)
        if values:
            st.bar_chart(pd.Series(values).sort_values(ascending=False).head(20))
        else:
            st.info(f"No {title.lower()} to display.")

if "result" in st.session_state:
    result = st.session_state.result
    detected_language = result["language"]
    category_scores = result["scores"]
    categories = sorted(result["categories"], key=lambda item: item[1], reverse=True)
    tagging_result = result["tagging"]
    elapsed = result["elapsed"]
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Categories", len(categories))
    col2.metric("Highest category probability", f"{max(category_scores.values()):.1%}")
    col3.metric("Language", detected_language)
    col4.metric("Tags", len(tagging_result["tags"]))

    st.subheader("Predicted categories")
    st.write(categories if categories else "No categories exceed the threshold.")

    left, right = st.columns(2)
    with left:
        st.subheader("Tags")
        st.write(tagging_result["tags"] if tagging_result["tags"] else ["No tags found"])
    with right:
        st.subheader("Named entities")
        st.dataframe(
            pd.DataFrame(tagging_result["entities"]),
            use_container_width=True,
            hide_index=True
        )

    st.subheader("Context")
    st.dataframe(
        pd.DataFrame(tagging_result["contexts"]),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Category probabilities")
    score_data = pd.DataFrame(
        [{"Category": name, "Score": score} for name, score in category_scores.items()]
    ).sort_values("Score", ascending=False)
    st.bar_chart(score_data.set_index("Category"))

    st.caption(f"Processing time: {elapsed * 1000:.1f} ms")

#Session
st.header("Session monitoring")
history = pd.DataFrame(st.session_state.history)
if history.empty:
    st.info("Analyze documents to see session statistics and trends.")
else:
    total_time = history["elapsed"].sum()
    columns = st.columns(4)
    columns[0].metric("Documents", len(history))
    columns[1].metric("Average latency", f"{history['elapsed'].mean() * 1000:.1f} ms")
    columns[2].metric("Processing speed", f"{len(history) / total_time:.2f} documents/s" if total_time > 0 else "N/A")
    columns[3].metric("Average highest category probability", f"{history['confidence'].mean():.1%}")
    st.caption("Session only. Latency includes model loading on the first request.")

    st.subheader("Language breakdown")
    st.bar_chart(history["language"].value_counts().rename("Documents"))
    for field, title in (("categories", "Categories"), ("tags", "Tags")):
        counts = history[["time", field]].explode(field).dropna(subset=[field])
        st.subheader(f"{title} frequency")
        if counts.empty:
            st.info(f"No {title.lower()} in this session.")
            continue
        st.bar_chart(counts[field].value_counts().rename("Count"))
        counts["time"] = counts["time"].dt.floor("min")
        trend = counts.groupby(["time", field]).size().unstack(fill_value=0)
        st.subheader(f"{title} over time")
        st.line_chart(trend)

# Classification evaluation section
st.header("Classification evaluation")
model_dir = Path(os.environ.get("CLASSIFIER_PATH", DEFAULT_MODEL_DIR))
default_report = ROOT / "evaluation.json"
report_path = Path(os.environ.get(
    "EVALUATION_REPORT",
    default_report if default_report.is_file() else model_dir / "performance_metrics.json",
))
if not report_path.is_file():
    st.info("No evaluation report found. Run evaluate.py to produce one.")
else:
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if not isinstance(report, dict) or not isinstance(report.get("overall"), dict):
            raise ValueError("Expected an evaluation report with overall metrics.")
        if "model" in report and Path(report["model"]).resolve() != model_dir.resolve():
            raise ValueError("The evaluation report refers to a different model directory.")
        metadata_path = model_dir / "metadata.json"
        if metadata_path.is_file() and report_path.stat().st_mtime < metadata_path.stat().st_mtime:
            st.warning("The evaluation report predates the current model metadata; rerun evaluation if the model changed.")
        overall = report["overall"]
        micro, macro = overall["micro"], overall["macro"]
        columns = st.columns(4)
        columns[0].metric("Exact-match accuracy", f"{overall['accuracy']:.1%}" if "accuracy" in overall else "Unavailable")
        columns[1].metric("Micro precision", f"{micro['precision']:.1%}")
        columns[2].metric("Micro recall", f"{micro['recall']:.1%}")
        columns[3].metric("Micro F1", f"{micro['f1']:.1%}")
        st.write(f"Macro precision: {macro['precision']:.1%} | Macro recall: {macro['recall']:.1%} | Macro F1: {macro['f1']:.1%}")
        st.caption(
            f"Report: {report_path} | Split: {report['split']} | Samples: {overall['samples']} | "
            f"Threshold: {report['threshold']} | Per-language sample limit: {report.get('max_samples_per_language', 'not recorded')}"
        )
        st.caption("Exact-match accuracy requires every predicted category to match the labeled categories. Evaluation is separate from live predictions.")
        per_language = report.get("per_language", {})
        if per_language:
            st.subheader("Performance by language")
            rows = []
            for language, metrics in per_language.items():
                rows.append({
                    "Language": language,
                    "Samples": metrics["samples"],
                    "Accuracy": metrics.get("accuracy"),
                    "Precision": metrics["micro"]["precision"],
                    "Recall": metrics["micro"]["recall"],
                    "F1": metrics["micro"]["f1"],
                })
            st.dataframe(pd.DataFrame(rows), hide_index=True)
            language = st.selectbox("Error analysis language", list(per_language))
            errors = per_language[language].get("errors")
            if errors is not None:
                st.subheader(f"Classification errors: {language}")
                st.dataframe(pd.DataFrame(errors).sort_values(
                    ["false_positives", "false_negatives"], ascending=False
                ), hide_index=True)
            else:
                st.info("Rerun evaluation to include exact-match accuracy and category-level errors.")
        else:
            st.info("Run evaluation for each language to see language-specific performance and errors.")
    except (OSError, ValueError, TypeError, KeyError) as error:
        st.error(f"Cannot display evaluation report {report_path}: {error}")
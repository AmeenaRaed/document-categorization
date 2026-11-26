import sys
import time
import os
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.tagger import detect_language, tag_document
from models.text_classifier import DEFAULT_MODEL_DIR, load_classifier, predict_categories

@st.cache_resource
def cached_classifier(model_dir, metadata_mtime, weights_mtime):
    return load_classifier(model_dir)

st.set_page_config(page_title="Document Categorization", layout="wide")
st.title("Document Categorization and Tagging")

language_choice = st.selectbox("Language", ["auto", "en", "de", "fr"])
threshold = st.slider("Category probability threshold", 0.0, 1.0, 0.5, 0.05)
text = st.text_area("Document text", height=240)
uploaded_file = st.file_uploader("Or upload a text document", type=["txt"])

if uploaded_file:
    text = uploaded_file.getvalue().decode("utf-8")

if st.button("Analyze document", type="primary"):
    if not text.strip():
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
    detected_language = detect_language(text) if language_choice == "auto" else language_choice
    model, tokenizer, metadata = cached_classifier(
        str(model_dir), metadata_file.stat().st_mtime_ns, weights_file.stat().st_mtime_ns
    )
    category_scores = predict_categories(text, model, tokenizer, metadata)
    categories = [(name, score) for name, score in category_scores.items() if score > threshold]
    tagging_result = tag_document(text, detected_language)
    elapsed = time.perf_counter() - start

    col1, col2, col3 = st.columns(3)
    col1.metric("Categories", len(categories))
    col2.metric("Highest category probability", f"{max(category_scores.values()):.1%}")
    col3.metric("Language", detected_language)

    st.subheader("Predicted categories")
    categories.sort(key=lambda x: x[1], reverse=True)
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
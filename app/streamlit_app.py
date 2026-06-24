from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from takemeter.predict import TakeMeterClassifier  # noqa: E402


st.set_page_config(page_title="TakeMeter", page_icon="🏀", layout="centered")
st.title("TakeMeter")
st.caption("Classify r/nba discourse as analysis, hot_take, or reaction.")


@st.cache_resource
def load_classifier() -> TakeMeterClassifier:
    return TakeMeterClassifier()


text = st.text_area("Post or comment", height=180, placeholder="Paste an r/nba comment here...")
if st.button("Classify", type="primary", disabled=not text.strip()):
    classifier = load_classifier()
    result = classifier.classify(text)
    st.metric("Label", str(result["label"]))
    st.metric("Confidence", f"{float(result['confidence']):.1%}")



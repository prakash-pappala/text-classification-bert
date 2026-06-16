import streamlit as st
from classifier import classify

st.set_page_config(page_title="Text Classifier", page_icon="🏷️")
st.title("🏷️ Text Classification")
st.markdown("Classify any text into custom categories using DistilBERT.")

text = st.text_area("Input Text", height=150, placeholder="Enter text to classify...")

labels_input = st.text_input(
    "Categories (comma separated)",
    value="politics, sports, technology, business, entertainment"
)

if st.button("Classify", use_container_width=True):
    if not text.strip():
        st.warning("Please enter some text.")
    elif not labels_input.strip():
        st.warning("Please enter at least one category.")
    else:
        labels = [l.strip() for l in labels_input.split(",")]
        with st.spinner("Classifying..."):
            top_label, top_score, scores = classify(text, labels)

        st.markdown("---")
        st.success(f"**Predicted Category: {top_label}** ({round(top_score * 100, 2)}% confidence)")

        st.markdown("### All Scores")
        for label, score in sorted(scores.items(), key=lambda x: x[1], reverse=True):
            st.progress(score, text=f"{label}: {round(score * 100, 2)}%")

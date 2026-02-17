import streamlit as st
import PyPDF2
import docx
import re
from transformers import pipeline

# -----------------------------
# 1. Helper Functions
# -----------------------------

def clean_text(text):
    """Remove unwanted spaces, page numbers, etc."""
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'Page \d+', '', text)
    return text.strip()

def extract_text_from_pdf(pdf_file):
    """Extract text from a PDF file (max 50 pages)."""
    reader = PyPDF2.PdfReader(pdf_file)
    num_pages = len(reader.pages)

    if num_pages > 50:
        st.error(f"PDF has {num_pages} pages. Please upload a file with less than 50 pages.")
        return None

    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"

    return clean_text(text)

def extract_text_from_docx(docx_file):
    """Extract text from a DOCX file."""
    doc = docx.Document(docx_file)
    text = "\n".join([para.text for para in doc.paragraphs])
    return clean_text(text)

# -----------------------------
# 2. Summarization Setup
# -----------------------------

st.sidebar.header("⚙️ Settings")

model_choice = st.sidebar.selectbox(
    "Choose Model",
    [
        "google/flan-t5-large",
        "facebook/bart-large-cnn",
        "facebook/bart-base",
        "google/flan-t5-small"
    ]
)

@st.cache_resource
def load_model(model_name):
    return pipeline("summarization", model=model_name)

summarizer = load_model(model_choice)

# -----------------------------
# 3. Summarization Logic
# -----------------------------

def summarize_text(text, summary_length=450):
    """
    Summarize long text safely by splitting into chunks.
    summary_length is used as max_length for generation (in tokens).
    """

    max_chunk_size = 600
    max_length = summary_length
    min_length = max(50, int(summary_length * 0.25))

    words = text.split()

    # Short text - summarize directly
    if len(words) <= max_chunk_size:
        out = summarizer(
            text,
            max_length=max_length,
            min_length=min_length,
            do_sample=False
        )
        return out[0]["summary_text"]

    # Long text - split into chunks
    chunks = [
        " ".join(words[i:i + max_chunk_size])
        for i in range(0, len(words), max_chunk_size)
    ]

    summaries = []
    status_placeholder = st.empty()

    for i, chunk in enumerate(chunks, 1):
        status_placeholder.info(f"📄 Summarizing part {i}/{len(chunks)}...")
        try:
            out = summarizer(
                chunk,
                max_length=max_length,
                min_length=min_length,
                do_sample=False
            )
            summaries.append(out[0]["summary_text"])
        except Exception as e:
            st.error(f"❌ Error summarizing chunk {i}: {e}")

    # Combine and refine final summary
    status_placeholder.info("✨ Refining final summary...")
    combined = " ".join(summaries)

    try:
        final_out = summarizer(
            combined,
            max_length=max_length + 50,
            min_length=min_length,
            do_sample=False
        )
        final_summary = final_out[0]["summary_text"]
    except Exception:
        final_summary = combined

    status_placeholder.empty()
    return final_summary

# -----------------------------
# 0. Page Config
# -----------------------------
st.set_page_config(
    page_title="AI Document Summarizer",
    page_icon="📑",
    layout="centered"
)

# -----------------------------
# 4. Streamlit UI
# -----------------------------

# Project Title
st.markdown(
    "<h1 style='text-align: center;'>📑 AI DOCUMENT SUMMARIZER</h1>",
    unsafe_allow_html=True
)

# Project Description (2 lines)
st.markdown(
    """
    <p style='text-align: center; font-size: 16px;'>
    An AI-powered application that summarizes PDF, DOCX, and TXT documents<br>
    using advanced Natural Language Processing techniques.
    </p>
    """,
    unsafe_allow_html=True
)

st.markdown("---")

# File Upload Section
uploaded_file = st.file_uploader(
    "Upload PDF, DOCX, or TXT file",
    type=["pdf", "docx", "txt"]
)

# Text Input
text_input = st.text_area("Or paste your text here")

# Output Style
output_style = st.radio(
    "Output Style",
    ["Paragraph", "Bullet Points"]
)

# Summarize Button
if st.button("Summarize"):
    text = ""

    if uploaded_file:
        if uploaded_file.name.endswith(".pdf"):
            text = extract_text_from_pdf(uploaded_file)
        elif uploaded_file.name.endswith(".docx"):
            text = extract_text_from_docx(uploaded_file)
        elif uploaded_file.name.endswith(".txt"):
            text = uploaded_file.read().decode("utf-8")

    elif text_input.strip():
        text = text_input

    if not text:
        st.error("Please upload a file or paste text.")
    else:
        with st.spinner("Summarizing..."):
            summary = summarize_text(text)

        st.subheader("✨ Summary")

        if output_style == "Bullet Points":
            for line in summary.split("."):
                if line.strip():
                    st.write("•", line.strip())
        else:
            st.write(summary)




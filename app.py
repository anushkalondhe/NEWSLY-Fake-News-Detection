import string
import streamlit as st
import pickle
import re
from pathlib import Path

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="NEWSLY | Fake News Detection",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).resolve().parent

# --------------------------------------------------
# LOAD TRAINED MODEL AND VECTORIZER
# --------------------------------------------------

@st.cache_resource
def load_model():
    with open(BASE_DIR / "svm_model.pkl", "rb") as file:
        model = pickle.load(file)

    with open(BASE_DIR / "tfidf_vectorizer.pkl", "rb") as file:
        vectorizer = pickle.load(file)

    return model, vectorizer


try:
    svm, tfidf = load_model()
except Exception as e:
    st.error(f"Unable to load model files: {e}")
    st.stop()


# --------------------------------------------------
# TEXT PREPROCESSING
# --------------------------------------------------

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"\d+", "", text)
    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )
    return text
# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "news_input" not in st.session_state:
    st.session_state.news_input = ""

if "prediction" not in st.session_state:
    st.session_state.prediction = None

if "decision_score" not in st.session_state:
    st.session_state.decision_score = None

if "recognized_features" not in st.session_state:
    st.session_state.recognized_features = None


def clear_input():
    st.session_state.news_input = ""
    st.session_state.prediction = None
    st.session_state.decision_score = None
    st.session_state.recognized_features = None


def load_sample(sample):
    st.session_state.news_input = sample
    st.session_state.prediction = None
    st.session_state.decision_score = None
    st.session_state.recognized_features = None


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
/* Hide Streamlit top header and toolbar */
header[data-testid="stHeader"] {
    display: none;
}

[data-testid="stToolbar"] {
    display: none;
}

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

/* Main page */
.stApp {
    background-color: #f4f7fc;
    color: #17243a;
}

/* Remove default top padding */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

/* Header */
.hero {
    background: linear-gradient(120deg, #101d36, #1d3c68);
    padding: 38px 42px;
    border-radius: 20px;
    color: white;
    margin-bottom: 28px;
}

/* NEWSLY brand name */
.hero .brand {
    font-size: 42px !important;
    font-weight: 900 !important;
    letter-spacing: 8px !important;
    color: #8dbaff !important;
    margin-bottom: 25px !important;
}

/* Tagline */
.hero h1 {
    font-size: 28px !important;
    font-weight: 600 !important;
    line-height: 1.4 !important;
    color: #ffffff !important;
    margin: 5px 0 12px 0 !important;
}

.hero p {
    color: #d5e2f5;
    font-size: 17px;
    margin-bottom: 0;
}

/* Technology tags */
.tag {
    display: inline-block;
    background: rgba(255,255,255,0.12);
    color: #e6efff;
    padding: 7px 13px;
    border-radius: 20px;
    margin: 16px 6px 0 0;
    font-size: 12px;
}

/* Section headings */
.section-heading {
    color: #172b4d;
    font-size: 23px;
    font-weight: 750;
    margin-top: 12px;
    margin-bottom: 8px;
}

.muted {
    color: #68778d;
    font-size: 14px;
}

/* Cards */
.info-card {
    background: white;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #e3eaf4;
    margin-bottom: 15px;
    min-height: 125px;
}

.info-card h3 {
    color: #18345b;
    font-size: 17px;
    margin-bottom: 8px;
}

.info-card p {
    color: #68778d;
    font-size: 14px;
}

/* Result cards */
.result-card {
    padding: 25px;
    border-radius: 15px;
    margin-top: 20px;
    margin-bottom: 15px;
}

.fake-result {
    background: #fff0f0;
    border: 1px solid #ffcaca;
}

.real-result {
    background: #eaf8f0;
    border: 1px solid #b8e8ca;
}

.result-title {
    font-size: 25px;
    font-weight: 800;
    margin-bottom: 7px;
}

.fake-text {
    color: #b42318;
}

.real-text {
    color: #137547;
}

/* Text area */
.stTextArea textarea {
    background-color: white;
    color: #17243a;
    border: 1px solid #d8e1ed;
    border-radius: 12px;
    font-size: 15px;
}

/* Buttons */
.stButton button {
    border-radius: 10px;
    font-weight: 650;
    min-height: 43px;
}

/* Footer */
.footer {
    text-align: center;
    color: #7c899b;
    font-size: 13px;
    padding: 25px 0 5px 0;
}


/* Model diagnostics - improve metric visibility */
[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] p {
    color: #68778d !important;
}

[data-testid="stMetricValue"],
[data-testid="stMetricValue"] div {
    color: #172b4d !important;
    font-weight: 800 !important;
}
\n</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HERO SECTION
# --------------------------------------------------


# HERO SECTION

st.html("""
<div class="hero">
    <div class="brand">📰 NEWSLY</div>

    <h1>Know the news.<br>Question the truth.</h1>

    <p>
        An intelligent news classification platform powered by
        Machine Learning and Natural Language Processing.
    </p>

    <div>
        <span class="tag">MACHINE LEARNING</span>
        <span class="tag">NLP</span>
        <span class="tag">TF-IDF</span>
        <span class="tag">SUPPORT VECTOR MACHINE</span>
    </div>
</div>
""")



# --------------------------------------------------
# INTRODUCTION
# --------------------------------------------------

st.markdown(
    '<div class="section-heading">Analyze a News Article</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="muted">Paste a news article below to classify its text using our trained machine learning model.</p>',
    unsafe_allow_html=True
)


# --------------------------------------------------
# SAMPLE ARTICLES
# --------------------------------------------------

sample_fake = """
The government has announced that every citizen will receive a
free smartphone and laptop next week. People only need to click
a link and submit their bank details to claim the offer.
The announcement has not been officially verified.
"""

sample_real = """
The Reserve Bank of India announced new banking regulations.
Officials said the measures aim to improve financial stability,
strengthen financial institutions, protect depositors and support
economic growth. The central bank stated that the changes will
help maintain transparency and improve the country's financial
system.
"""

st.markdown("**Try a sample article**")

sample_col1, sample_col2, sample_col3 = st.columns([1, 1, 2])

with sample_col1:
    st.button(
        "🧪 Sample A",
        use_container_width=True,
        on_click=load_sample,
        args=(sample_fake,)
    )

with sample_col2:
    st.button(
        "📰 Sample B",
        use_container_width=True,
        on_click=load_sample,
        args=(sample_real,)
    )

with sample_col3:
    st.caption("Sample articles are for testing the interface, not verified news reports.")


# --------------------------------------------------
# NEWS INPUT
# --------------------------------------------------

news_text = st.text_area(
    "Enter news content",
    key="news_input",
    height=220,
    placeholder="Paste the complete news article or headline here..."
)

word_count = len(news_text.split())
character_count = len(news_text)

count_col1, count_col2, count_col3 = st.columns([1, 1, 3])

with count_col1:
    st.caption(f"Words: **{word_count}**")

with count_col2:
    st.caption(f"Characters: **{character_count}**")


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

button_col1, button_col2 = st.columns([2, 1])

with button_col1:
    predict_clicked = st.button(
        "🔍 Analyze News",
        type="primary",
        use_container_width=True
    )

with button_col2:
    st.button(
        "↻ Clear",
        use_container_width=True,
        on_click=clear_input
    )


if predict_clicked:

    if not news_text.strip():
        st.warning("Please enter a news article before analyzing.")

    else:
        with st.spinner("Analyzing the news content..."):

            cleaned_news = clean_text(news_text)

            transformed_news = tfidf.transform([cleaned_news])

            prediction = svm.predict(transformed_news)[0]
            decision_score = svm.decision_function(transformed_news)[0]

            st.session_state.prediction = prediction
            st.session_state.decision_score = float(decision_score)
            st.session_state.recognized_features = int(transformed_news.nnz)


# --------------------------------------------------
# DISPLAY RESULT
# --------------------------------------------------

if st.session_state.prediction is not None:

    prediction = st.session_state.prediction

    # IMPORTANT:
    # Confirm these class labels against your notebook's
    # original training labels before relying on the result.
    LABEL_MAP = {
        0: "FAKE",
        1: "REAL"
    }

    result = LABEL_MAP.get(prediction, str(prediction)).upper()

    st.markdown("---")
    st.markdown(
        '<div class="section-heading">Analysis Result</div>',
        unsafe_allow_html=True
    )

    if result == "FAKE":

        st.markdown("""
        <div class="result-card fake-result">
            <div class="result-title fake-text">
                ⚠️ FAKE NEWS
            </div>
            <p style="color:#6d3434;">
                The model has classified this text as likely fake
                based on patterns learned during training.
            </p>
        </div>
        """, unsafe_allow_html=True)

    elif result == "REAL":

        st.markdown("""
        <div class="result-card real-result">
            <div class="result-title real-text">
                ✓ REAL NEWS
            </div>
            <p style="color:#315b43;">
                The model has classified this text as likely real
                based on patterns learned during training.
            </p>
        </div>
        """, unsafe_allow_html=True)

    else:
        st.warning(f"Model returned an unexpected class: {prediction}")


# --------------------------------------------------
# MODEL DIAGNOSTICS
if st.session_state.prediction is not None:
    st.markdown("### Model Diagnostics")

    col1, col2 = st.columns(2)

    col1.metric(
        "SVM Decision Score",
        f"{st.session_state.decision_score:+.4f}"
    )

    col2.metric(
        "Recognized Features",
        st.session_state.recognized_features
    )

    st.caption(
        "Positive score indicates REAL (class 1); "
        "negative score indicates FAKE (class 0). "
        "This score is not a probability or confidence percentage."
    )


# HOW IT WORKS
# --------------------------------------------------

st.markdown("---")

st.markdown(
    '<div class="section-heading">How NEWSLY Works</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="muted">The application follows a machine learning text-classification pipeline.</p>',
    unsafe_allow_html=True
)

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown("""
    <div class="info-card">
        <h3>01. Input</h3>
        <p>News text is provided by the user for analysis.</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-card">
        <h3>02. Preprocessing</h3>
        <p>Text is cleaned and prepared for feature extraction.</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="info-card">
        <h3>03. TF-IDF</h3>
        <p>Text is converted into numerical feature vectors.</p>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown("""
    <div class="info-card">
        <h3>04. SVM</h3>
        <p>The trained classifier predicts the text category.</p>
    </div>
    """, unsafe_allow_html=True)


# --------------------------------------------------
# ABOUT PROJECT
# --------------------------------------------------

with st.expander("About the Project"):

    st.markdown("""
    **NEWSLY – Fake News Detection Using Machine Learning**

    NEWSLY is a text-classification application developed to
    distinguish between fake and real news articles using
    supervised machine learning.

    **Technology Stack**
    - Python
    - Streamlit
    - Natural Language Processing (NLP)
    - TF-IDF Vectorization
    - Support Vector Machine (SVM)

    **Model Workflow**

    News Dataset → Text Preprocessing → TF-IDF Feature Extraction
    → SVM Classification → Prediction
    """)


# --------------------------------------------------
# DISCLAIMER
# --------------------------------------------------

st.info(
    "Disclaimer: NEWSLY is an academic machine learning project. "
    "Its output is a model prediction based on learned text patterns, "
    "not independent fact-checking. Always verify important information "
    "using reliable sources."
)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("""
<div class="footer">
    <b>NEWSLY</b> · Machine Learning Project<br>
    Built with Python and Streamlit
</div>
""", unsafe_allow_html=True)

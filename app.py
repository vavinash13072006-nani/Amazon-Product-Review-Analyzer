import pandas as pd
import streamlit as st

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

st.set_page_config(
    page_title="Amazon Product Review Analyzer",
    page_icon="📦",
    layout="wide"
)

st.markdown("""
<style>

.stApp {
    background-color: white;
}

.stApp h1 {
    text-align: center;
    color: black;
    font-weight: bold;
}

.stTextArea textarea {
    background-color: #FFF8E7 !important;
    color: black !important;
    font-size: 18px;
    border: 2px solid #FF9900 !important;
    border-radius: 10px;
}

.stButton > button {
    background-color: #FF9900 !important;
    color: black !important;
    border-radius: 10px;
    height: 50px;
    width: 250px;
    font-size: 18px;
    font-weight: bold;
    border: none;
}

.stButton > button:hover {
    background-color: #FFC107 !important;
}

.metric-box {
    padding: 20px;
    border-radius: 15px;
    background-color: #FFF8E7;
    border: 2px solid #FF9900;
    text-align: center;
    margin-bottom: 20px;
    color: black;
}

section[data-testid="stSidebar"] {
    background-color: #FFE082;
}

section[data-testid="stSidebar"] * {
    color: black !important;
}

</style>
""", unsafe_allow_html=True)


@st.cache_resource
def train_model():

    data = pd.read_csv(
        "train.csv",
        header=None,
        names=["sentiment", "title", "review"]
    )

    data["sentiment"] = data["sentiment"].map({
        1: "negative",
        2: "positive"
    })

    data = data.head(50000)

    data["full_review"] = (
        data["title"].astype(str)
        + " "
        + data["review"].astype(str)
    )

    vectorizer = TfidfVectorizer(max_features=15000)

    X = vectorizer.fit_transform(data["full_review"])

    y = data["sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model = LogisticRegression(max_iter=1000)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    return model, vectorizer, accuracy


model, vectorizer, accuracy = train_model()

st.sidebar.title("📌 Project Information")

st.sidebar.info("""
### Technologies Used

- Python
- NLP
- TF-IDF
- Logistic Regression
- Scikit-Learn
- Streamlit

### Dataset

- Amazon Review Polarity Dataset
- 50,000 Amazon Reviews

### Features

- Sentiment Analysis
- Real-Time Prediction
- Confidence Score
- Accuracy Evaluation
""")

st.markdown(
    """
    <h1 style="
        color:black;
        text-align:center;
        font-size:50px;
        font-weight:bold;">
        📦 Amazon Product Review Analyzer
    </h1>
    """,
    unsafe_allow_html=True
)

st.markdown(
    f"""
    <div class="metric-box">
        <h3>📊 Model Accuracy</h3>
        <h2>{accuracy * 100:.2f}%</h2>
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown(
    "<h4 style='color:black;'>✍️ Enter Customer Review</h4>",
    unsafe_allow_html=True
)

review = st.text_area(
    "",
    placeholder="Example: This product exceeded my expectations and works perfectly."
)

if st.button("🔍 Predict Sentiment"):

    if review.strip() == "":
        st.warning("Please enter a review.")

    else:

        review_vector = vectorizer.transform([review])

        result = model.predict(review_vector)

        probability = model.predict_proba(review_vector)

        confidence = max(probability[0]) * 100

        if result[0] == "positive":

            st.success("😊 Positive Review")

        else:

            st.error("😞 Negative Review")

        st.info(f"Confidence Score: {confidence:.2f}%")

st.markdown("---")

st.markdown(
    """
    <div style="
        text-align:center;
        color:black;
        font-size:16px;
        font-weight:bold;">
        Developed by Avinash | Amazon Product Review Sentiment Analysis Project
    </div>
    """,
    unsafe_allow_html=True
)
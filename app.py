
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from text_cleaning import clean_text

st.set_page_config(
    page_title="Spam SMS Classifier",
    page_icon="📩",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = Path("spam_model.pkl")
VECTORIZER_PATH = Path("tfidf_vectorizer.pkl")
METRICS_PATH = Path("metrics.json")


# ---------- UI helpers ----------
st.markdown(
    """
    <style>
        .hero {
            padding: 1.2rem 1.4rem;
            border: 1px solid rgba(128,128,128,0.22);
            border-radius: 18px;
            background: linear-gradient(135deg, rgba(79,70,229,0.08), rgba(236,72,153,0.05));
            margin-bottom: 1rem;
        }
        .hero h1 {
            margin: 0;
            font-size: 2.0rem;
        }
        .hero p {
            margin: 0.35rem 0 0 0;
            color: #666;
        }
        .soft-card {
            border: 1px solid rgba(128,128,128,0.16);
            border-radius: 16px;
            padding: 1rem 1rem 0.5rem 1rem;
            background: rgba(255,255,255,0.02);
        }
        .small-note {
            color: #777;
            font-size: 0.92rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    metrics = {}
    if METRICS_PATH.exists():
        try:
            metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        except Exception:
            metrics = {}
    return model, vectorizer, metrics


def load_metrics_safe(metrics: dict):
    return {
        "accuracy": metrics.get("accuracy", 0.966),
        "precision": metrics.get("precision", 0.991),
        "recall": metrics.get("recall", 0.752),
        "f1_score": metrics.get("f1_score", 0.855),
        "model": metrics.get("model", "Logistic Regression"),
        "vectorizer": metrics.get("vectorizer", "TF-IDF"),
        "cross_validation": metrics.get("cross_validation", {}),
        "confusion_matrix": metrics.get("confusion_matrix", [[965, 1], [37, 112]]),
        "top_spam_tokens": metrics.get("top_spam_tokens", []),
        "top_ham_tokens": metrics.get("top_ham_tokens", []),
    }


def predict_message(message: str, model, vectorizer, threshold: float = 0.5):
    cleaned = clean_text(message)
    vectorized = vectorizer.transform([cleaned])

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(vectorized)[0]
        ham_prob = float(proba[0])
        spam_prob = float(proba[1])
    else:
        score = model.decision_function(vectorized)[0]
        spam_prob = float(1 / (1 + np.exp(-score)))
        ham_prob = float(1 - spam_prob)

    prediction = "SPAM" if spam_prob >= threshold else "HAM"
    confidence = spam_prob if prediction == "SPAM" else ham_prob

    return {
        "prediction": prediction,
        "ham_prob": ham_prob,
        "spam_prob": spam_prob,
        "confidence": confidence,
        "cleaned": cleaned,
    }


def get_top_tokens_for_message(message: str, vectorizer, model, top_n: int = 8):
    """
    Lightweight explanation for linear models.
    Works well for models that expose feature_log_prob_.
    """
    if not hasattr(model, "feature_log_prob_"):
        return []

    cleaned = clean_text(message)
    tokens = cleaned.split()
    vocab = vectorizer.vocabulary_

    scores = []
    seen = set()

    for token in tokens:
        if token in vocab and token not in seen:
            idx = vocab[token]
            spam_score = float(model.feature_log_prob_[1][idx])
            ham_score = float(model.feature_log_prob_[0][idx])
            diff = spam_score - ham_score
            scores.append((token, diff))
            seen.add(token)

    scores.sort(key=lambda x: abs(x[1]), reverse=True)
    return scores[:top_n]


def find_message_column(df: pd.DataFrame):
    candidates = [
        "message", "text", "sms", "content", "review", "comment",
        "v2", "body", "sentence", "msg", "mail"
    ]
    for col in candidates:
        if col in df.columns:
            return col

    object_cols = [c for c in df.columns if df[c].dtype == "object"]
    if object_cols:
        return object_cols[0]
    return None


def render_feature_list(title, items):
    st.markdown(f"**{title}**")
    if not items:
        st.caption("No feature summary available.")
        return

    rows = []
    for item in items[:10]:
        if isinstance(item, dict):
            token = item.get("token", "")
            score = item.get("score", 0)
        else:
            token, score = item
        rows.append({"Token": token, "Score": round(float(score), 4)})

    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def set_example(text: str):
    st.session_state.message_input = text


def clear_message():
    st.session_state.message_input = ""


def clear_history():
    st.session_state.history = []


def analyze_current_message(model, vectorizer, threshold):
    message = st.session_state.message_input.strip()
    if not message:
        st.warning("Please enter a message first.")
        return

    result = predict_message(message, model, vectorizer, threshold=threshold)

    st.session_state.last_result = result

    if result["prediction"] == "SPAM":
        st.error(f"🚨 SPAM detected — confidence {result['spam_prob']:.1%}")
    else:
        st.success(f"✅ HAM detected — confidence {result['ham_prob']:.1%}")

    c1, c2, c3 = st.columns(3)
    c1.metric("Spam probability", f"{result['spam_prob']:.1%}")
    c2.metric("Ham probability", f"{result['ham_prob']:.1%}")
    c3.metric("Applied threshold", f"{threshold:.0%}")

    st.progress(int(result["spam_prob"] * 100))
    st.code(result["cleaned"], language="text")

    contributions = get_top_tokens_for_message(message, vectorizer, model)
    if contributions:
        st.markdown("### Why the model leaned that way")
        expl_df = pd.DataFrame(
            [
                {
                    "Token": token,
                    "Direction": "Leans spam" if score > 0 else "Leans ham",
                    "Strength": round(abs(score), 4),
                }
                for token, score in contributions
            ]
        )
        st.dataframe(expl_df, hide_index=True, width="stretch")

    st.session_state.history.append(
        {
            "Message": message,
            "Prediction": result["prediction"],
            "Spam Probability": round(result["spam_prob"], 4),
            "Ham Probability": round(result["ham_prob"], 4),
            "Threshold": round(threshold, 2),
        }
    )


# ---------- Load model ----------
model, vectorizer, metrics = load_artifacts()
metrics = load_metrics_safe(metrics)

if "history" not in st.session_state:
    st.session_state.history = []

if "message_input" not in st.session_state:
    st.session_state.message_input = ""

if "last_result" not in st.session_state:
    st.session_state.last_result = None

# ---------- Header ----------
st.markdown(
    """
    <div class="hero">
        <h1>📩 Spam SMS Classification & Risk Detection</h1>
        <p>Classify messages as <b>Spam</b> or <b>Ham</b>, inspect model confidence, and test batch uploads in one clean interface.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------- Sidebar ----------
with st.sidebar:
    st.title("📊 Model Overview")
    st.caption("Quick snapshot of the trained classifier.")

    st.metric("Accuracy", f"{metrics['accuracy']:.1%}")
    st.metric("Precision", f"{metrics['precision']:.1%}")
    st.metric("Recall", f"{metrics['recall']:.1%}")
    st.metric("F1-Score", f"{metrics['f1_score']:.1%}")

    threshold = st.slider("Spam threshold", 0.10, 0.95, 0.50, 0.01)
    st.markdown("---")
    st.markdown(f"**Model:** {metrics['model']}")
    st.markdown(f"**Vectorizer:** {metrics['vectorizer']}")

    cv = metrics.get("cross_validation", {})
    if cv:
        st.markdown(f"**CV mean F1:** {cv.get('mean_f1', 'N/A')}")
        st.markdown(f"**CV std:** {cv.get('std_f1', 'N/A')}")

    st.markdown("---")
    st.caption("Trained on SMS text data and packaged for Streamlit deployment.")

# ---------- Main layout ----------
tab_single, tab_batch, tab_history, tab_model = st.tabs(
    ["Single Message", "Batch CSV", "History", "Model Insight"]
)

# ========== Single Message ==========
with tab_single:
    left, right = st.columns([1.4, 1], gap="large")

    with left:
        st.markdown("### Try the classifier")
        st.text_area(
            "Enter a message",
            key="message_input",
            height=170,
            placeholder="Type or paste an SMS here...",
        )

        ex1, ex2, ex3, ex4 = st.columns(4)
        ex1.button(
            "Load Ham",
            use_container_width=True,
            on_click=set_example,
            args=("Hey, are we still meeting for lunch tomorrow?",),
        )
        ex2.button(
            "Load Spam",
            use_container_width=True,
            on_click=set_example,
            args=("URGENT! You have won a FREE prize. Text WIN to claim now.",),
        )
        ex3.button(
            "Load Work",
            use_container_width=True,
            on_click=set_example,
            args=("Please review the attached file and share your feedback.",),
        )
        ex4.button(
            "Clear",
            use_container_width=True,
            on_click=clear_message,
        )

        st.button(
            "Analyze Message",
            type="primary",
            width="stretch",
            on_click=analyze_current_message,
            args=(model, vectorizer, threshold),
        )

        if st.session_state.last_result:
            st.markdown("#### Last result")
            last = st.session_state.last_result
            st.write(
                {
                    "Prediction": last["prediction"],
                    "Spam probability": f"{last['spam_prob']:.2%}",
                    "Ham probability": f"{last['ham_prob']:.2%}",
                    "Cleaned text": last["cleaned"],
                }
            )

    with right:
        st.markdown("### Quick actions")
        st.info(
            "Use the buttons to test example messages, or move to the Batch CSV tab to classify many messages at once."
        )

        st.markdown("### Model behavior")
        render_feature_list("Top spam indicators", metrics.get("top_spam_tokens", []))
        render_feature_list("Top ham indicators", metrics.get("top_ham_tokens", []))

# ========== Batch CSV ==========
with tab_batch:
    st.markdown("### Upload a CSV file")
    st.caption("The app will try to detect a text column automatically.")

    uploaded = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded is not None:
        try:
            batch_df = pd.read_csv(uploaded)
            msg_col = find_message_column(batch_df)

            if msg_col is None:
                st.error("No suitable text column was found in the uploaded CSV.")
            else:
                pred_results = []
                for msg in batch_df[msg_col].fillna("").astype(str).tolist():
                    if not msg.strip():
                        pred_results.append(
                            {
                                "Message": msg,
                                "Prediction": "EMPTY",
                                "Spam Probability": "",
                                "Ham Probability": "",
                            }
                        )
                        continue

                    res = predict_message(msg, model, vectorizer, threshold=threshold)
                    pred_results.append(
                        {
                            "Message": msg,
                            "Prediction": res["prediction"],
                            "Spam Probability": round(res["spam_prob"], 4),
                            "Ham Probability": round(res["ham_prob"], 4),
                        }
                    )

                out_df = pd.DataFrame(pred_results)
                st.success(f"Processed {len(out_df)} rows using column '{msg_col}'.")
                st.dataframe(out_df, hide_index=True, width="stretch", height=360)

                st.download_button(
                    "Download batch results",
                    data=out_df.to_csv(index=False).encode("utf-8"),
                    file_name="spam_predictions.csv",
                    mime="text/csv",
                    width="stretch",
                )

        except Exception as e:
            st.error(f"Could not read the CSV file: {e}")
    else:
        st.caption("No file uploaded yet.")

# ========== History ==========
with tab_history:
    st.markdown("### Prediction history")
    if st.session_state.history:
        history_df = pd.DataFrame(st.session_state.history[::-1])
        st.dataframe(history_df, hide_index=True, width="stretch", height=320)

        hist_csv = history_df.to_csv(index=False).encode("utf-8")
        c1, c2 = st.columns(2)
        c1.download_button(
            "Download history CSV",
            data=hist_csv,
            file_name="prediction_history.csv",
            mime="text/csv",
            width="stretch",
        )
        c2.button(
            "Clear history",
            width="stretch",
            on_click=clear_history,
        )
    else:
        st.info("No predictions yet. Try analyzing a message first.")

# ========== Model Insight ==========
with tab_model:
    st.markdown("### Model snapshot")
    a, b, c, d = st.columns(4)
    a.metric("Accuracy", f"{metrics['accuracy']:.1%}")
    b.metric("Precision", f"{metrics['precision']:.1%}")
    c.metric("Recall", f"{metrics['recall']:.1%}")
    d.metric("F1-Score", f"{metrics['f1_score']:.1%}")

    st.markdown("#### Confusion matrix")
    cm = metrics.get("confusion_matrix", [[965, 1], [37, 112]])
    cm_df = pd.DataFrame(
        cm,
        index=["Actual Ham", "Actual Spam"],
        columns=["Pred Ham", "Pred Spam"],
    )
    st.dataframe(cm_df, width="stretch")

    st.markdown("#### Technical approach")
    st.write(
        """
        1. Data loading  
        2. Text cleaning  
        3. TF-IDF feature extraction  
        4. Train/test split  
        5. Logistic Regression training  
        6. Cross-validation  
        7. Evaluation  
        8. Streamlit deployment
        """
    )

st.markdown("---")
st.caption("Built with Python, Scikit-learn, Pandas, NumPy, and Streamlit.")
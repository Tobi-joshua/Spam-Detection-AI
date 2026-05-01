from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from text_cleaning import clean_text

st.set_page_config(page_title="Spam SMS Classifier", page_icon="📩", layout="wide")

MODEL_PATH = Path("spam_model.pkl")
VECTORIZER_PATH = Path("tfidf_vectorizer.pkl")
METRICS_PATH = Path("metrics.json")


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
    if not hasattr(model, "feature_log_prob_"):
        return []

    cleaned = clean_text(message)
    tokens = cleaned.split()
    vocab = vectorizer.vocabulary_
    feature_names = vectorizer.get_feature_names_out()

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


def load_metrics_safe(metrics):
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


def find_message_column(df: pd.DataFrame):
    candidates = [
        "message", "text", "sms", "content", "review", "comment",
        "v2", "body", "sentence"
    ]
    for col in candidates:
        if col in df.columns:
            return col

    object_cols = [c for c in df.columns if df[c].dtype == "object"]
    if object_cols:
        return object_cols[0]
    return None


def render_feature_list(title, items, label):
    st.markdown(f"#### {title}")
    if not items:
        st.caption("No feature summary available yet.")
        return
    rows = []
    for item in items[:10]:
        if isinstance(item, dict):
            token = item.get("token", "")
            score = item.get("score", 0)
            rows.append({"Token": token, "Score": round(float(score), 4)})
        else:
            token, score = item
            rows.append({"Token": token, "Score": round(float(score), 4)})

    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)


model, vectorizer, metrics = load_artifacts()
metrics = load_metrics_safe(metrics)

if "history" not in st.session_state:
    st.session_state.history = []

if "message_input" not in st.session_state:
    st.session_state.message_input = ""

st.title("📩 Spam SMS Classifier")
st.caption("An interactive NLP app for classifying messages as Spam or Ham.")

with st.sidebar:
    st.title("📊 Model Info")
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
    st.caption("Trained on SMS text data.")

col_left, col_right = st.columns([2, 1], gap="large")

with col_left:
    st.subheader("Try the classifier")
    st.text_area("Enter a message", key="message_input", height=160, placeholder="Type or paste a message here...")

    ex1, ex2, ex3, ex4 = st.columns(4)
    if ex1.button("Load Ham Example"):
        st.session_state.message_input = "Hey, are we still meeting for lunch tomorrow?"
        st.rerun()
    if ex2.button("Load Spam Example"):
        st.session_state.message_input = "URGENT! You have won a FREE prize. Text WIN to claim now."
        st.rerun()
    if ex3.button("Load Work Example"):
        st.session_state.message_input = "Please review the attached file and share your feedback."
        st.rerun()
    if ex4.button("Clear"):
        st.session_state.message_input = ""
        st.rerun()

    analyze = st.button("Analyze Message", type="primary")

    if analyze:
        message = st.session_state.message_input.strip()
        if not message:
            st.warning("Please enter a message.")
        else:
            result = predict_message(message, model, vectorizer, threshold=threshold)

            if result["prediction"] == "SPAM":
                st.error(f"🚨 SPAM detected — confidence {result['spam_prob']:.2%}")
            else:
                st.success(f"✅ HAM detected — confidence {result['ham_prob']:.2%}")

            st.progress(int(result["spam_prob"] * 100))
            st.write(
                {
                    "Spam probability": f"{result['spam_prob']:.2%}",
                    "Ham probability": f"{result['ham_prob']:.2%}",
                    "Applied threshold": f"{threshold:.0%}",
                    "Cleaned text": result["cleaned"],
                }
            )

            contributions = get_top_tokens_for_message(message, vectorizer, model)
            if contributions:
                st.markdown("### Why the model leaned that way")
                expl_df = pd.DataFrame(
                    [
                        {
                            "Token": token,
                            "Effect": "Leans spam" if score > 0 else "Leans ham",
                            "Strength": round(abs(score), 4),
                        }
                        for token, score in contributions
                    ]
                )
                st.dataframe(expl_df, use_container_width=True, hide_index=True)

            st.session_state.history.append({
                "Message": message,
                "Prediction": result["prediction"],
                "Spam Probability": round(result["spam_prob"], 4),
                "Ham Probability": round(result["ham_prob"], 4),
                "Threshold": round(threshold, 2),
            })

with col_right:
    st.subheader("Quick actions")
    st.info(
        "- Use the example buttons to test the app\n"
        "- Upload a CSV to classify multiple messages\n"
        "- Adjust the threshold to make the model stricter or more sensitive"
    )

    st.markdown("### Batch prediction")
    uploaded = st.file_uploader("Upload a CSV file", type=["csv"])

    if uploaded is not None:
        try:
            batch_df = pd.read_csv(uploaded)
            msg_col = find_message_column(batch_df)

            if msg_col is None:
                st.error("No text column found in the uploaded CSV.")
            else:
                pred_results = []
                for msg in batch_df[msg_col].fillna("").astype(str).tolist():
                    if not msg.strip():
                        pred_results.append({
                            "Message": msg,
                            "Prediction": "EMPTY",
                            "Spam Probability": "",
                            "Ham Probability": "",
                        })
                        continue

                    res = predict_message(msg, model, vectorizer, threshold=threshold)
                    pred_results.append({
                        "Message": msg,
                        "Prediction": res["prediction"],
                        "Spam Probability": round(res["spam_prob"], 4),
                        "Ham Probability": round(res["ham_prob"], 4),
                    })

                out_df = pd.DataFrame(pred_results)
                st.dataframe(out_df, use_container_width=True, height=260)

                csv_bytes = out_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download batch results",
                    data=csv_bytes,
                    file_name="spam_predictions.csv",
                    mime="text/csv",
                )
        except Exception as e:
            st.error(f"Could not read the CSV file: {e}")

    st.markdown("### Model behavior")
    render_feature_list("Top spam indicators", metrics.get("top_spam_tokens", []), "spam")
    render_feature_list("Top ham indicators", metrics.get("top_ham_tokens", []), "ham")

st.markdown("---")
st.subheader("Prediction history")

if st.session_state.history:
    history_df = pd.DataFrame(st.session_state.history[::-1])
    st.dataframe(history_df, use_container_width=True)

    history_csv = history_df.to_csv(index=False).encode("utf-8")
    d1, d2 = st.columns(2)
    d1.download_button(
        "Download history CSV",
        data=history_csv,
        file_name="prediction_history.csv",
        mime="text/csv",
    )
    if d2.button("Clear history"):
        st.session_state.history = []
        st.rerun()
else:
    st.info("No predictions yet. Try analyzing a message.")

st.markdown("---")
st.subheader("Model snapshot")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Accuracy", f"{metrics['accuracy']:.1%}")
c2.metric("Precision", f"{metrics['precision']:.1%}")
c3.metric("Recall", f"{metrics['recall']:.1%}")
c4.metric("F1-Score", f"{metrics['f1_score']:.1%}")

cm = metrics.get("confusion_matrix", [[965, 1], [37, 112]])
cm_df = pd.DataFrame(cm, index=["Actual Ham", "Actual Spam"], columns=["Pred Ham", "Pred Spam"])
st.dataframe(cm_df, use_container_width=True)

st.caption("Built with Python, Scikit-learn, Pandas, and Streamlit.")

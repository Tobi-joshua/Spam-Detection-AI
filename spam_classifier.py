import json
from pathlib import Path

import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from text_cleaning import clean_text


DATA_PATH = Path("spam.csv")
MODEL_PATH = Path("spam_model.pkl")
VECTORIZER_PATH = Path("tfidf_vectorizer.pkl")
METRICS_PATH = Path("metrics.json")

RANDOM_STATE = 42


def load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="latin-1")

    if {"v1", "v2"}.issubset(df.columns):
        df = df[["v1", "v2"]].copy()
        df.columns = ["label", "message"]
    elif {"label", "message"}.issubset(df.columns):
        df = df[["label", "message"]].copy()
    else:
        # Fallback: try to find one text column and one label column
        text_col = next((c for c in df.columns if df[c].dtype == "object"), None)
        if text_col is None:
            raise ValueError("Could not identify the message column in the dataset.")
        label_col = next((c for c in df.columns if c != text_col), None)
        if label_col is None:
            raise ValueError("Could not identify the label column in the dataset.")
        df = df[[label_col, text_col]].copy()
        df.columns = ["label", "message"]

    df = df.dropna(subset=["label", "message"]).copy()

    label_map = {"ham": 0, "spam": 1, 0: 0, 1: 1, "0": 0, "1": 1}
    df["label"] = df["label"].map(lambda x: label_map.get(str(x).lower(), label_map.get(x, x)))

    df = df[df["label"].isin([0, 1])].copy()
    df["label"] = df["label"].astype(int)
    df["clean_message"] = df["message"].apply(clean_text)

    return df


def top_tokens_for_class(vectorizer, model, class_index, top_n=15):
    feature_names = vectorizer.get_feature_names_out()
    log_probs = model.feature_log_prob_[class_index]
    top_indices = log_probs.argsort()[::-1][:top_n]
    return [
        {"token": feature_names[i], "score": float(log_probs[i])}
        for i in top_indices
    ]


def main():
    df = load_dataset(DATA_PATH)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_message"],
        df["label"],
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=df["label"],
    )

    vectorizer = TfidfVectorizer(
        max_features=4000,
        ngram_range=(1, 2),
        min_df=2,
        stop_words="english",
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)
    model.fit(X_train_vec, y_train)

    predictions = model.predict(X_test_vec)
    probabilities = model.predict_proba(X_test_vec)[:, 1]

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)
    cm = confusion_matrix(y_test, predictions).tolist()
    report = classification_report(y_test, predictions, output_dict=True, zero_division=0)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
        vectorizer.transform(df["clean_message"]),
        df["label"],
        cv=cv,
        scoring="f1",
        n_jobs=None,
    )

    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)

    metrics = {
        "model": "Logistic Regression",
        "vectorizer": "TF-IDF",
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "accuracy": round(float(accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "confusion_matrix": cm,
        "classification_report": report,
        "cross_validation": {
            "mean_f1": round(float(cv_scores.mean()), 4),
            "std_f1": round(float(cv_scores.std()), 4),
            "fold_scores": [round(float(s), 4) for s in cv_scores],
        },
        "top_spam_tokens": top_tokens_for_class(vectorizer, model, 1),
        "top_ham_tokens": top_tokens_for_class(vectorizer, model, 0),
    }

    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("Training complete.")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")
    print("Confusion matrix:", cm)
    print("Saved model to:", MODEL_PATH)
    print("Saved vectorizer to:", VECTORIZER_PATH)
    print("Saved metrics to:", METRICS_PATH)


if __name__ == "__main__":
    main()

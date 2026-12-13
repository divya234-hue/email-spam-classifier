import math
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_ROOT / "dataset" / "spam.csv"
MODEL_PATH = PROJECT_ROOT / "model" / "spam_classifier.pkl"


def load_dataset(dataset_path: Path) -> pd.DataFrame:
    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}. "
            "Place spam.csv in the project's dataset directory."
        )
    if dataset_path.stat().st_size == 0:
        raise ValueError(f"Dataset file is empty: {dataset_path}")

    try:
        data = pd.read_csv(dataset_path, encoding="latin-1")
    except pd.errors.EmptyDataError as error:
        raise ValueError(f"Dataset contains no CSV columns: {dataset_path}") from error

    if len(data.columns) < 2:
        raise ValueError(
            "Dataset must contain at least two columns: a label and a message."
        )

    data = data.iloc[:, :2].copy()
    data.columns = ["label", "message"]
    data = data.dropna(subset=["label", "message"])
    data["label"] = data["label"].astype(str).str.strip().str.lower()
    data["message"] = data["message"].astype(str).str.strip()
    data = data[data["message"].ne("")]

    invalid_labels = sorted(set(data["label"]) - {"ham", "spam"})
    if invalid_labels:
        raise ValueError(
            "Labels must be 'ham' or 'spam'; found: "
            + ", ".join(repr(label) for label in invalid_labels)
        )

    counts = data["label"].value_counts()
    if not {"ham", "spam"}.issubset(counts.index):
        raise ValueError("Dataset must contain both ham and spam examples.")
    if (counts < 2).any() or math.ceil(len(data) * 0.2) < 2:
        raise ValueError(
            "Dataset is too small for a stratified 80/20 split; "
            "include at least two examples of each label and ten rows total."
        )

    data["label"] = data["label"].map({"ham": 0, "spam": 1})
    return data


def train_model(
    dataset_path: Path = DATASET_PATH,
    model_path: Path = MODEL_PATH,
) -> Pipeline:
    data = load_dataset(dataset_path)
    features = data["message"]
    labels = data["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    stop_words="english",
                    lowercase=True,
                    max_features=5000,
                    ngram_range=(1, 2),
                ),
            ),
            ("classifier", MultinomialNB()),
        ]
    )

    print(f"Training with {len(X_train)} rows; testing with {len(X_test)} rows.")
    print(f"Class counts: {data['label'].value_counts().sort_index().to_dict()}")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    print(f"\nAccuracy: {accuracy_score(y_test, predictions):.4f}")
    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Ham", "Spam"],
            zero_division=0,
        )
    )
    print("Confusion matrix (rows=true, columns=predicted; Ham, Spam):")
    print(confusion_matrix(y_test, predictions, labels=[0, 1]))

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    print(f"\nModel saved to {model_path}")
    return model


if __name__ == "__main__":
    train_model()

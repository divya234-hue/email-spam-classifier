import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# 1. Load dataset
DATA_PATH = "data/processed/emails.csv"

df = pd.read_csv(DATA_PATH)

# 2. Data validation
df = df.dropna(subset=["message", "label"])
df["message"] = df["message"].astype(str)
df = df[df["message"].str.strip() != ""]

print("Dataset shape:", df.shape)

print("\nClass distribution:")
print(df["label"].value_counts())


# 3. Features and target
X = df["message"]
y = df["label"]


# 4. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# 5. Models
models = {
    "Naive Bayes": MultinomialNB(),

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ),

    "Linear SVM": CalibratedClassifierCV(
        estimator=LinearSVC(
            class_weight="balanced"
        ),
        method="sigmoid",
        cv=5
    )
}


results = []

best_f1 = -1
best_pipeline = None
best_model_name = None


# 6. Train and evaluate
for name, model in models.items():

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            stop_words="english",
            max_features=20000,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95
        )),

        ("classifier", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    print("\n" + "=" * 45)
    print("Model:", name)
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))

    print("\nClassification Report:")

    print(classification_report(
        y_test,
        predictions,
        target_names=["Ham", "Spam"],
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    if f1 > best_f1:

        best_f1 = f1
        best_pipeline = pipeline
        best_model_name = name


# 7. Save comparison results
os.makedirs("reports", exist_ok=True)

results_df = pd.DataFrame(results)

results_df.to_csv(
    "reports/model_comparison.csv",
    index=False
)


# 8. Save best model
os.makedirs("models", exist_ok=True)

joblib.dump(
    best_pipeline,
    "models/spam_classifier.pkl"
)


print("\n" + "=" * 45)

print("BEST MODEL:", best_model_name)
print("BEST F1 SCORE:", round(best_f1, 4))

print("Model saved: models/spam_classifier.pkl")
print("Comparison saved: reports/model_comparison.csv")

print("\nProbability prediction is now supported!")
from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline


MODEL_PATH = Path(__file__).resolve().parent / "model" / "spam_classifier.pkl"


def load_model(model_path: Path = MODEL_PATH) -> Pipeline:
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}. Run train.py first."
        )

    model = joblib.load(model_path)
    if not isinstance(model, Pipeline):
        raise TypeError(f"Expected a scikit-learn Pipeline in {model_path}.")
    return model


def predict_spam(message: str, model: Pipeline) -> tuple[str, float]:
    if not message.strip():
        raise ValueError("Message must not be empty.")

    prediction = int(model.predict([message])[0])
    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError("Loaded model does not contain a spam class (label 1).")

    probabilities = model.predict_proba([message])[0]
    spam_probability = float(probabilities[classes.index(1)])
    result = "SPAM" if prediction == 1 else "NOT SPAM"
    return result, spam_probability


def main() -> None:
    model = load_model()
    messages = [
        "Congratulations! You won a free iPhone. Click here!",
        "Hey, are we meeting tomorrow?",
    ]

    for message in messages:
        result, spam_probability = predict_spam(message, model)
        print(f"\nMessage: {message}")
        print(f"Prediction: {result}")
        print(f"Spam Probability: {spam_probability * 100:.2f}%")


if __name__ == "__main__":
    main()

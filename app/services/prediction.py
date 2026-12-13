import joblib

MODEL_PATH = "models/spam_classifier.pkl"

model = joblib.load(MODEL_PATH)


def predict_email(message: str):

    prediction = model.predict([message])[0]

    if prediction == 1:
        result = "Spam"
    else:
        result = "Ham"

    return {
        "prediction": result,
        "is_spam": bool(prediction)
    }
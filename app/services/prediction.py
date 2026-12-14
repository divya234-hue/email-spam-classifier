import joblib

MODEL_PATH = "models/spam_classifier.pkl"

model = joblib.load(MODEL_PATH)


def predict_email(message: str):

    prediction = int(model.predict([message])[0])

    # Convert email into TF-IDF features
    tfidf = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]

    features = tfidf.transform([message])
    coefficients = classifier.coef_[0]

    # Calculate each word's contribution
    contributions = features.multiply(coefficients).toarray()[0]

    feature_names = tfidf.get_feature_names_out()

    # Find words that influenced the prediction
    if prediction == 1:
        indices = contributions.argsort()[::-1]
        important_words = [
            feature_names[i]
            for i in indices
            if contributions[i] > 0
        ][:5]
    else:
        indices = contributions.argsort()
        important_words = [
            feature_names[i]
            for i in indices
            if contributions[i] < 0
        ][:5]

    return {
        "prediction": "Spam" if prediction == 1 else "Ham",
        "is_spam": bool(prediction),
        "important_words": important_words
    }
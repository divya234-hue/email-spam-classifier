# 📧 Email Spam Classifier

An AI-powered Email Spam Classification System built using Python, TF-IDF Vectorization, and Machine Learning. The system classifies email messages as **Spam** or **Ham (Not Spam)** and provides important words that influenced the prediction.

## 🚀 Project Overview



Email spam is a common problem that exposes users to unwanted messages, phishing attempts, and fraudulent offers.
This project uses Natural Language Processing (NLP) and Machine Learning to automatically identify spam emails.

It compares multiple machine learning algorithms and selects the best-performing model based on F1-score.

## ✨ Features

- **Email Classification:** Identifies emails as Spam or Ham.
- **TF-IDF Vectorization:** Converts text into numerical features.
- **Multiple ML Models:** Compares Naive Bayes, Logistic Regression, and Linear SVM.
- **Model Evaluation:** Calculates Accuracy, Precision, Recall, and F1-score.
- **Explainable AI:** Identifies words influencing the model's prediction.
- **Spam Probability:** Provides estimated Spam and Ham probabilities.
- **Confidence Score:** Displays the probability assigned to the predicted class.
- **FastAPI Backend:** Provides a REST API for email classification.
- **Streamlit Frontend:** Provides an interactive interface.
- **Docker Support:** Packages the backend application into a container.

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| NLP | TF-IDF Vectorizer |
| Algorithms | Naive Bayes, Logistic Regression, Linear SVM |
| Data Processing | Pandas, NumPy |
| Backend | FastAPI |
| Frontend | Streamlit |
| API Testing | Swagger UI |
| Model Serialization | Joblib |
| Containerization | Docker |
| Version Control | Git & GitHub |

## 📂 Project Structure

```text
email-spam-classifier/
│
├── app/
│   ├── main.py
│   └── services/
│       └── prediction.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── dataset/
│
├── models/
│   └── spam_classifier.pkl
│
├── reports/
│   └── model_comparison.csv
│
├── ml_train.py
├── preprocess.py
├── predict.py
├── streamlit_app.py
│
├── Dockerfile
├── requirements.txt
├── .gitignore
├── .dockerignore
└── README.md
```

## 📊 Dataset

This project uses the Apache SpamAssassin Public Mail Corpus.

The dataset contains two categories:

- **Ham (0):** Legitimate email messages.
- **Spam (1):** Unwanted or suspicious email messages.

After preprocessing and duplicate removal:

| Category | Records |
|---|---:|
| Ham | 2,473 |
| Spam | 479 |
| Total | 2,952 |

The dataset is divided into training and testing sets using an 80:20 split with stratification.

## ⚙️ Machine Learning Workflow

1. Load the email dataset.
2. Extract email subjects and text content.
3. Clean and preprocess the email messages.
4. Remove duplicate records.
5. Convert text into numerical features using TF-IDF.
6. Train multiple machine learning models.
7. Evaluate models using classification metrics.
8. Select the best model based on F1-score.
9. Save the trained model using Joblib.
10. Use the model for email predictions.

## 🧠 Model Comparison

Three machine learning algorithms are evaluated:

- Multinomial Naive Bayes
- Logistic Regression
- Linear Support Vector Machine (SVM)

The best-performing model is selected based on its F1-score.

The model comparison results are saved in:

```text
reports/model_comparison.csv
```

### Previous Evaluation Results

The earlier model evaluation, before probability calibration, produced:

| Metric | Linear SVM |
|---|---:|
| Accuracy | 98.98% |
| Precision | 97.87% |
| Recall | 95.83% |
| F1-Score | 96.84% |

**Note:** These are historical dataset test results, not a guarantee of performance on modern emails. Updated calibrated-model results should be reported separately after retraining.

## 🔍 Explainable AI

The system identifies important words that influenced its classification decision.

For example:

```text
Email: Congratulations! You won a free gift.
       Click here to claim your prize.

Prediction: Spam

Important Words:
- free
- click
- congratulations
```

These words represent model feature contributions and should not be interpreted as definitive explanations of an email's intent.

## 📈 Probability Estimation

The calibrated Linear SVM model can provide estimated probabilities for both classes.

Example response:

```json
{
    "prediction": "Spam",
    "is_spam": true,
    "spam_probability": 95.5,
    "ham_probability": 4.5,
    "confidence": 95.5,
    "important_words": [
        "free",
        "click",
        "gift"
    ]
}
```

*Example values only. Actual predictions depend on the trained model.*

## 🖥️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/divya234-hue/email-spam-classifier.git
```

### 2. Navigate to Project

```bash
cd email-spam-classifier
```

### 3. Create Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate Virtual Environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

## 🏋️ Model Training

Run preprocessing:

```bash
python preprocess.py
```

Train and evaluate the models:

```bash
python ml_train.py
```

The selected model will be saved in:

```text
models/spam_classifier.pkl
```

## ⚡ Running the Application

### Start FastAPI Backend

```bash
uvicorn app.main:app --reload
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

### Start Streamlit Frontend

Open another terminal and run:

```bash
streamlit run streamlit_app.py
```

The Streamlit interface allows users to enter email messages and view classification results.

## 🐳 Docker Deployment

Build the Docker image:

```bash
docker build -t email-spam-classifier .
```

Run the container:

```bash
docker run -d -p 8000:8000 --name spam-classifier-container email-spam-classifier
```

Open API documentation:

```text
http://localhost:8000/docs
```

### Docker Hub

Docker image:

`divya0826/email-spam-classifier:latest`

## 🔮 Future Improvements

- Train and evaluate using a larger, more diverse modern email dataset.
- Improve generalization to short and modern email messages.
- Add email attachment and URL analysis.
- Improve phishing detection.
- Add model monitoring and performance tracking.
- Deploy the application to a cloud platform.
- Improve the frontend with interactive visualizations.

## ⚠️ Limitations

- The training corpus contains historical emails from 2002–2003.
- Modern email patterns may differ significantly from the training data.
- Probability scores are estimates, not guarantees of correctness.
- The system is an academic machine learning project and should not be treated as a complete email security solution.

## 👩‍💻 Author

**Divya Bharti**

B.Tech – Artificial Intelligence & Data Science

GitHub: [divya234-hue](https://github.com/divya234-hue)

---

⭐ If you find this project useful, consider giving it a star!

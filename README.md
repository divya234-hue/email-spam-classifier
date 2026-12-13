# 📧 Email Spam Classifier

A Machine Learning project that classifies email messages as **Spam** or **Ham (Not Spam)** using TF-IDF Vectorization and Multinomial Naive Bayes.

**GitHub Repository:** https://github.com/divya234-hue/email-spam-classifier

## 🚀 Project Overview

Email spam is a common problem that affects users by filling inboxes with unwanted and potentially harmful messages.

This project uses Natural Language Processing (NLP) and Machine Learning to identify spam messages automatically.

The model converts text messages into numerical features using TF-IDF and predicts whether a message is spam or legitimate.

## ✨ Features

- Email spam and ham classification
- Text preprocessing
- TF-IDF text vectorization
- Multinomial Naive Bayes algorithm
- Model training and evaluation
- Saved model using Joblib
- Docker configuration

## 🛠️ Technologies Used

- Python
- Pandas
- Scikit-learn
- TF-IDF Vectorizer
- Multinomial Naive Bayes
- Joblib
- Docker

## 📁 Project Structure

```text
email-spam-classifier/
│
├── dataset/
│   └── spam.csv
│
├── model/
│   ├── data.csv
│   └── spam_classifier.pkl
│
├── train.py
├── predict.py
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/divya234-hue/email-spam-classifier.git
```

### 2. Navigate to Project Directory

```bash
cd email-spam-classifier
```

### 3. Create Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate Virtual Environment

For Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

## 🧠 Train the Model

Run the following command:

```bash
python train.py
```

The script trains the classifier, evaluates its performance, and saves the trained model inside the `model/` directory.

## 🔍 Make Predictions

Run:

```bash
python predict.py
```

## 📊 Model Performance

The model was evaluated using a train-test split.

| Metric | Result |
|---|---:|
| Training Samples | 48 |
| Testing

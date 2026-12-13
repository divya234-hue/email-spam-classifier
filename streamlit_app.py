import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000/predict"

st.set_page_config(
    page_title="Email Spam Classifier",
    page_icon="📧",
    layout="centered"
)

st.title("📧 Email Spam Classifier")
st.write("AI-powered email spam detection using TF-IDF and Machine Learning.")

st.divider()

email = st.text_area(
    "Enter your email message",
    placeholder="Paste your email content here...",
    height=200
)

if st.button("Check Email", use_container_width=True):

    if not email.strip():
        st.warning("Please enter an email message.")

    else:
        try:
            with st.spinner("Analyzing email..."):

                response = requests.post(
                    API_URL,
                    json={"message": email},
                    timeout=15
                )

            response.raise_for_status()
            result = response.json()

            if result["is_spam"]:
                st.error("🚨 This email is SPAM!")
            else:
                st.success("✅ This email is HAM (Not Spam).")

            st.write("### Prediction Details")
            st.write("**Classification:**", result["prediction"])

        except requests.exceptions.ConnectionError:
            st.error("Backend is not running. Please start FastAPI first.")

        except requests.exceptions.RequestException as error:
            st.error(f"API error: {error}")

st.divider()

st.caption("Built with Python, Scikit-learn, TF-IDF, FastAPI and Streamlit.")
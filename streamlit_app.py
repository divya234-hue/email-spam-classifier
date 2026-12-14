import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000/predict"

# Page configuration
st.set_page_config(
    page_title="Email Spam Classifier",
    page_icon="📧",
    layout="centered"
)

# Application heading
st.title("📧 Email Spam Classifier")

st.write(
    "AI-powered email spam detection using "
    "TF-IDF and Linear SVM."
)

st.divider()

# Email input
email = st.text_area(
    "Enter your email message",
    placeholder="Paste your email content here...",
    height=200
)

# Prediction button
if st.button("🔍 Check Email", use_container_width=True):

    if not email.strip():

        st.warning("Please enter an email message.")

    else:

        try:

            with st.spinner("Analyzing your email..."):

                response = requests.post(
                    API_URL,
                    json={"message": email},
                    timeout=15
                )

                response.raise_for_status()

                result = response.json()

            # Prediction result
            st.divider()
            st.subheader("📊 Prediction Result")

            if result["is_spam"]:

                st.error("🚨 This email is SPAM!")

            else:

                st.success("✅ This email is HAM (Not Spam).")

            st.write(
                "**Classification:**",
                result["prediction"]
            )

            # Explainable AI
            st.divider()
            st.subheader("🔍 Why this prediction?")

            important_words = result.get(
                "important_words", []
            )

            if important_words:

                st.write(
                    "Words influencing the model's prediction:"
                )

                st.write(", ".join(important_words))

            else:

                st.info("No important words identified.")

        except requests.exceptions.ConnectionError:

            st.error(
                "Backend is not running. "
                "Please start FastAPI first."
            )

        except requests.exceptions.Timeout:

            st.error("Request timed out. Please try again.")

        except requests.exceptions.RequestException as error:

            st.error(f"API error: {error}")

        except (KeyError, ValueError):

            st.error("Invalid response received from backend.")

# Footer
st.divider()

st.caption(
    "Built with Python, Scikit-learn, TF-IDF, "
    "Linear SVM, FastAPI and Streamlit."
)
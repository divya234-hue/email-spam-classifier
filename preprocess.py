import os
import pandas as pd
from email import policy
from email.parser import BytesParser


# 1. Extract email subject and body
def extract_email(file_path):

    try:
        with open(file_path, "rb") as file:
            msg = BytesParser(policy=policy.default).parse(file)

        subject = msg.get("subject", "")

        body = ""

        if msg.is_multipart():

            for part in msg.walk():

                if part.get_content_type() == "text/plain":

                    try:
                        body += part.get_content()

                    except Exception:
                        continue

        else:

            if msg.get_content_type() == "text/plain":

                try:
                    body = msg.get_content()

                except Exception:
                    body = ""

        text = f"{subject} {body}"

        return " ".join(text.split())

    except Exception as error:

        print(f"Error reading {file_path}: {error}")

        return ""


# 2. Load emails from folders
def load_emails(folder_path, label):

    emails = []

    for filename in os.listdir(folder_path):

        file_path = os.path.join(folder_path, filename)

        if not os.path.isfile(file_path):
            continue

        text = extract_email(file_path)

        if text.strip():

            emails.append({
                "message": text,
                "label": label
            })

    return emails


# 3. Main preprocessing function
def main():

    print("Extracting Ham emails...")

    ham_emails = load_emails(
        "data/raw/easy_ham",
        0
    )

    print("Extracting Spam emails...")

    spam_emails = load_emails(
        "data/raw/spam",
        1
    )

    # 4. Combine both classes
    all_emails = ham_emails + spam_emails

    df = pd.DataFrame(all_emails)

    print("\nBefore cleaning:", len(df))

    # 5. Remove missing values
    df = df.dropna(subset=["message", "label"])

    # 6. Remove empty messages
    df["message"] = df["message"].astype(str)

    df = df[df["message"].str.strip() != ""]

    # 7. Validate labels
    df = df[df["label"].isin([0, 1])]

    # 8. Remove duplicate emails
    before = len(df)

    df = df.drop_duplicates(
        subset=["message"]
    )

    after = len(df)

    print("Duplicate emails removed:", before - after)

    # 9. Reset index
    df = df.reset_index(drop=True)

    # 10. Save processed dataset
    os.makedirs(
        "data/processed",
        exist_ok=True
    )

    output_path = "data/processed/emails.csv"

    df.to_csv(
        output_path,
        index=False
    )

    # 11. Display dataset information
    print("\nPreprocessing completed!")

    print("Total emails:", len(df))

    print("\nClass distribution:")

    print(df["label"].value_counts())

    print("\nDataset saved to:", output_path)


if __name__ == "__main__":
    main()

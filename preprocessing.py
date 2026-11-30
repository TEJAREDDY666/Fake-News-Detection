import pandas as pd
import re
import os


# ==========================================
# FIND PROJECT DIRECTORY
# ==========================================

# Get the main project folder
BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)


# ==========================================
# 1. LOAD DATASET
# ==========================================

def load_data():

    # Create correct paths to CSV files
    fake_path = os.path.join(
        BASE_DIR,
        "dataset",
        "Fake.csv"
    )

    true_path = os.path.join(
        BASE_DIR,
        "dataset",
        "True.csv"
    )

    print("Loading Fake News dataset...")
    print("Path:", fake_path)

    fake_data = pd.read_csv(fake_path)

    print("Loading True News dataset...")
    print("Path:", true_path)

    true_data = pd.read_csv(true_path)


    # ==========================================
    # ADD LABELS
    # ==========================================

    # 0 = Fake News
    # 1 = Real News

    fake_data["label"] = 0

    true_data["label"] = 1


    # ==========================================
    # COMBINE DATASETS
    # ==========================================

    data = pd.concat(
        [fake_data, true_data],
        ignore_index=True
    )

    return data


# ==========================================
# 2. CLEAN TEXT
# ==========================================

def clean_text(text):

    # Convert to string
    text = str(text)

    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(
        r"http\S+|www\S+|https\S+",
        "",
        text
    )

    # Remove punctuation and special characters
    text = re.sub(
        r"[^a-zA-Z\s]",
        "",
        text
    )

    # Remove extra spaces
    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


# ==========================================
# 3. PREPARE DATA
# ==========================================

def prepare_data():

    # Load combined dataset
    data = load_data()


    # ==========================================
    # HANDLE MISSING VALUES
    # ==========================================

    data["title"] = data["title"].fillna("")

    data["text"] = data["text"].fillna("")


    # ==========================================
    # COMBINE TITLE + TEXT
    # ==========================================

    data["content"] = (
        data["title"] +
        " " +
        data["text"]
    )


    # ==========================================
    # CLEAN CONTENT
    # ==========================================

    print("\nCleaning news text...")

    data["clean_content"] = data[
        "content"
    ].apply(clean_text)


    return data


# ==========================================
# TEST THE CODE
# ==========================================

if __name__ == "__main__":

    print("=" * 60)
    print("STARTING DATA PREPROCESSING")
    print("=" * 60)

    # Prepare data
    data = prepare_data()


    # ==========================================
    # DISPLAY RESULTS
    # ==========================================

    print("\n" + "=" * 60)
    print("DATA PREPROCESSING SUCCESSFUL")
    print("=" * 60)

    print(
        "\nTotal Articles:",
        len(data)
    )

    print(
        "\nFake News Count:",
        (data["label"] == 0).sum()
    )

    print(
        "Real News Count:",
        (data["label"] == 1).sum()
    )


    print(
        "\nDataset Columns:"
    )

    print(
        data.columns.tolist()
    )


    print(
        "\nFirst Cleaned Article:"
    )

    print(
        data["clean_content"].iloc[0]
    )


    print(
        "\nFirst 100 characters of cleaned text:"
    )

    print(
        data["clean_content"].iloc[0][:100]
    )
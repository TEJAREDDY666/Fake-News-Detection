import os
import joblib


# =====================================================
# 1. FIND PROJECT DIRECTORY
# =====================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)


# =====================================================
# 2. MODELS DIRECTORY
# =====================================================

MODELS_DIR = os.path.join(
    BASE_DIR,
    "models"
)


# =====================================================
# 3. LOAD TF-IDF VECTORIZER
# =====================================================

tfidf_path = os.path.join(
    MODELS_DIR,
    "tfidf.pkl"
)

vectorizer = joblib.load(
    tfidf_path
)


# =====================================================
# 4. LOAD MODELS
# =====================================================

models = {

    "Logistic Regression":
        joblib.load(
            os.path.join(
                MODELS_DIR,
                "logistic_model.pkl"
            )
        ),

    "KNN":
        joblib.load(
            os.path.join(
                MODELS_DIR,
                "knn.pkl"
            )
        ),

    "Random Forest":
        joblib.load(
            os.path.join(
                MODELS_DIR,
                "random_forest.pkl"
            )
        ),

    "Neural Network":
        joblib.load(
            os.path.join(
                MODELS_DIR,
                "neural_network.pkl"
            )
        )

}


# =====================================================
# 5. CLEAN TEXT FUNCTION
# =====================================================

import re


def clean_text(text):

    # Convert to lowercase

    text = text.lower()


    # Remove URLs

    text = re.sub(

        r"http\S+|www\S+|https\S+",

        "",

        text

    )


    # Remove special characters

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


# =====================================================
# 6. PREDICTION FUNCTION
# =====================================================

def predict_news(news_text):

    # Clean text

    cleaned_text = clean_text(
        news_text
    )


    # Convert text to TF-IDF

    text_vector = vectorizer.transform(

        [cleaned_text]

    )


    print(
        "\n" + "=" * 60
    )

    print(
        "PREDICTION RESULTS"
    )

    print(
        "=" * 60
    )


    # =================================================
    # PREDICT USING ALL MODELS
    # =================================================

    for model_name, model in models.items():

        prediction = model.predict(

            text_vector

        )[0]


        # 0 = Fake
        # 1 = Real

        if prediction == 0:

            result = "FAKE NEWS"

        else:

            result = "REAL NEWS"


        print(

            f"{model_name}: {result}"

        )


    print(
        "=" * 60
    )


# =====================================================
# 7. MAIN PROGRAM
# =====================================================

if __name__ == "__main__":

    print(
        "=" * 60
    )

    print(
        "AI FAKE NEWS DETECTION SYSTEM"
    )

    print(
        "=" * 60
    )


    print(
        "\nEnter a news article below."
    )

    print(
        "Type END when you finish."
    )


    # Take input

    lines = []


    while True:

        line = input()


        if line.strip().upper() == "END":

            break


        lines.append(
            line
        )


    # Combine lines

    news_text = " ".join(
        lines
    )


    # Check empty input

    if not news_text.strip():

        print(
            "\nNo news article entered."
        )

    else:

        # Make prediction

        predict_news(
            news_text
        )
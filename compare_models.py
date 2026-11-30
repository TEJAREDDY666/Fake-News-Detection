import os
import sys
import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from sklearn.model_selection import train_test_split


# =====================================================
# 1. FIND MAIN PROJECT DIRECTORY
# =====================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

sys.path.insert(0, BASE_DIR)


# =====================================================
# 2. IMPORT PREPROCESSING
# =====================================================

from utils.preprocessing import prepare_data


# =====================================================
# 3. MODELS DIRECTORY
# =====================================================

MODELS_DIR = os.path.join(
    BASE_DIR,
    "models"
)

print("=" * 60)
print("MODEL EVALUATION")
print("=" * 60)

print("\nModels directory:")
print(MODELS_DIR)


# =====================================================
# 4. LOAD DATA
# =====================================================

print("\nLoading dataset...")

data = prepare_data()

X = data["clean_content"]

y = data["label"]


# =====================================================
# 5. LOAD TF-IDF
# =====================================================

print("\nLoading TF-IDF vectorizer...")

tfidf_path = os.path.join(
    MODELS_DIR,
    "tfidf.pkl"
)

vectorizer = joblib.load(
    tfidf_path
)


# =====================================================
# 6. TRANSFORM TEXT
# =====================================================

print("Converting text to TF-IDF...")

X_tfidf = vectorizer.transform(X)


# =====================================================
# 7. SPLIT DATA
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(

    X_tfidf,

    y,

    test_size=0.20,

    random_state=42,

    stratify=y

)


# =====================================================
# 8. MODEL FILES
# =====================================================

models = {

    "Logistic Regression":
        "logistic_model.pkl",

    "KNN":
        "knn.pkl",

    "Random Forest":
        "random_forest.pkl",

    "Neural Network":
        "neural_network.pkl"

}


# =====================================================
# 9. STORE RESULTS
# =====================================================

results = []


# =====================================================
# 10. EVALUATE MODELS
# =====================================================

for model_name, model_file in models.items():

    print("\n" + "=" * 60)

    print(
        "Evaluating:",
        model_name
    )

    print("=" * 60)


    # Model path

    model_path = os.path.join(

        MODELS_DIR,

        model_file

    )


    print(
        "Loading:",
        model_path
    )


    # Load model

    model = joblib.load(
        model_path
    )


    # Predictions

    predictions = model.predict(
        X_test
    )


    # Metrics

    accuracy = accuracy_score(

        y_test,

        predictions

    )


    precision = precision_score(

        y_test,

        predictions,

        zero_division=0

    )


    recall = recall_score(

        y_test,

        predictions,

        zero_division=0

    )


    f1 = f1_score(

        y_test,

        predictions,

        zero_division=0

    )


    # Save results

    results.append({

        "Model": model_name,

        "Accuracy": round(
            accuracy,
            4
        ),

        "Precision": round(
            precision,
            4
        ),

        "Recall": round(
            recall,
            4
        ),

        "F1 Score": round(
            f1,
            4
        )

    })


    # Print metrics

    print(
        "\nAccuracy:",
        round(
            accuracy * 100,
            2
        ),
        "%"
    )

    print(
        "Precision:",
        round(
            precision * 100,
            2
        ),
        "%"
    )

    print(
        "Recall:",
        round(
            recall * 100,
            2
        ),
        "%"
    )

    print(
        "F1 Score:",
        round(
            f1 * 100,
            2
        ),
        "%"
    )


    # =================================================
    # CONFUSION MATRIX
    # =================================================

    cm = confusion_matrix(

        y_test,

        predictions

    )


    print(
        "\nConfusion Matrix:"
    )

    print(cm)


    print(
        "\nClassification Report:"
    )

    print(

        classification_report(

            y_test,

            predictions,

            target_names=[
                "Fake",
                "Real"
            ]

        )

    )


# =====================================================
# 11. CREATE RESULTS TABLE
# =====================================================

results_df = pd.DataFrame(
    results
)


print("\n" + "=" * 60)

print(
    "FINAL MODEL COMPARISON"
)

print("=" * 60)

print(
    results_df.to_string(
        index=False
    )
)


# =====================================================
# 12. SAVE RESULTS
# =====================================================

results_path = os.path.join(

    MODELS_DIR,

    "model_results.csv"

)

results_df.to_csv(

    results_path,

    index=False

)


print(
    "\nResults saved to:"
)

print(
    results_path
)


# =====================================================
# 13. FIND BEST MODEL
# =====================================================

best_model = results_df.loc[

    results_df[
        "F1 Score"
    ].idxmax()

]


print(
    "\n" + "=" * 60
)

print(
    "BEST MODEL"
)

print("=" * 60)

print(

    "Model:",

    best_model[
        "Model"
    ]

)

print(

    "Accuracy:",

    best_model[
        "Accuracy"
    ] * 100,

    "%"

)

print(

    "F1 Score:",

    best_model[
        "F1 Score"
    ] * 100,

    "%"

)


print(
    "\nMODEL EVALUATION COMPLETED SUCCESSFULLY!"
)
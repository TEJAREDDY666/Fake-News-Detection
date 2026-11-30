import os
import sys
import time
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split


# =========================================================
# 1. FIND MAIN PROJECT FOLDER
# =========================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

print("PROJECT DIRECTORY:")
print(BASE_DIR)


# =========================================================
# 2. ADD PROJECT TO PYTHON PATH
# =========================================================

sys.path.insert(
    0,
    BASE_DIR
)


# =========================================================
# 3. IMPORT PREPROCESSING
# =========================================================

from utils.preprocessing import prepare_data


# =========================================================
# 4. CREATE ABSOLUTE MODELS FOLDER PATH
# =========================================================

MODELS_DIR = os.path.join(
    BASE_DIR,
    "models"
)

os.makedirs(
    MODELS_DIR,
    exist_ok=True
)

print("\nMODELS DIRECTORY:")
print(MODELS_DIR)


# =========================================================
# 5. LOAD DATA
# =========================================================

print("\n" + "=" * 60)
print("LOADING DATASET")
print("=" * 60)

data = prepare_data()

X = data["clean_content"]

y = data["label"]


# =========================================================
# 6. TF-IDF
# =========================================================

print("\nCreating TF-IDF features...")

vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words="english"
)

X_tfidf = vectorizer.fit_transform(X)


# =========================================================
# 7. TRAIN TEST SPLIT
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(

    X_tfidf,

    y,

    test_size=0.20,

    random_state=42,

    stratify=y

)

print(
    "\nTraining Data:",
    X_train.shape
)

print(
    "Testing Data:",
    X_test.shape
)


# =========================================================
# 8. CREATE MODELS
# =========================================================

models = {

    "logistic_model":

        LogisticRegression(
            max_iter=1000
        ),

    "knn":

        KNeighborsClassifier(
            n_neighbors=5
        ),

    "random_forest":

        RandomForestClassifier(
            n_estimators=100,

            random_state=42,

            n_jobs=-1
        ),

    "neural_network":

        MLPClassifier(

            hidden_layer_sizes=(100,),

            max_iter=100,

            random_state=42,

            early_stopping=True

        )

}


# =========================================================
# 9. TRAIN ALL MODELS
# =========================================================

for name, model in models.items():

    print(
        "\n" + "=" * 60
    )

    print(
        "TRAINING:",
        name
    )

    print(
        "=" * 60
    )

    start_time = time.time()


    # Train model

    model.fit(

        X_train,

        y_train

    )


    end_time = time.time()


    print(

        "Training completed in",

        round(

            end_time - start_time,

            2

        ),

        "seconds"

    )


    # =====================================================
    # SAVE MODEL TO ABSOLUTE PATH
    # =====================================================

    model_path = os.path.join(

        MODELS_DIR,

        name + ".pkl"

    )


    joblib.dump(

        model,

        model_path

    )


    print(

        "Model saved successfully:"

    )

    print(

        model_path

    )


# =========================================================
# 10. SAVE TF-IDF VECTORIZER
# =========================================================

tfidf_path = os.path.join(

    MODELS_DIR,

    "tfidf.pkl"

)


joblib.dump(

    vectorizer,

    tfidf_path

)


print(

    "\nTF-IDF vectorizer saved:"

)

print(

    tfidf_path

)


# =========================================================
# 11. CHECK FILES
# =========================================================

print(

    "\n" + "=" * 60

)

print(

    "CHECKING MODELS FOLDER"

)

print(

    "=" * 60

)


for file in os.listdir(

    MODELS_DIR

):

    print(

        file

    )


# =========================================================
# 12. FINAL MESSAGE
# =========================================================

print(

    "\n" + "=" * 60

)

print(

    "ALL MODELS TRAINED SUCCESSFULLY!"

)

print(

    "=" * 60

)

print(

    "\nYour models are located at:"

)

print(

    MODELS_DIR

)
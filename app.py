from flask import Flask, render_template, request, jsonify
import joblib
import os
from collections import Counter

app = Flask(__name__)

# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

# ============================================================
# LOAD TRAINED MODELS
# ============================================================

try:
    logistic_model = joblib.load(
        os.path.join(MODEL_DIR, "logistic_model.pkl")
    )

    knn_model = joblib.load(
        os.path.join(MODEL_DIR, "knn.pkl")
    )

    random_forest_model = joblib.load(
        os.path.join(MODEL_DIR, "random_forest.pkl")
    )

    neural_network_model = joblib.load(
        os.path.join(MODEL_DIR, "neural_network.pkl")
    )

    tfidf = joblib.load(
        os.path.join(MODEL_DIR, "tfidf.pkl")
    )

    print("==========================================")
    print("ALL MODELS LOADED SUCCESSFULLY")
    print("==========================================")

except Exception as e:
    print("ERROR LOADING MODELS:")
    print(e)


# ============================================================
# HOME PAGE
# ============================================================

@app.route("/")
def home():
    return render_template("index.html")


# ============================================================
# PREDICTION API
# ============================================================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        # Get JSON data from website
        data = request.get_json()

        news_text = data.get("news", "").strip()

        # Check empty input
        if not news_text:
            return jsonify({
                "success": False,
                "message": "Please enter a news article."
            }), 400

        # Minimum text check
        if len(news_text) < 10:
            return jsonify({
                "success": False,
                "message": "Please enter a longer news article."
            }), 400

        # ====================================================
        # TF-IDF TRANSFORMATION
        # ====================================================

        news_vector = tfidf.transform([news_text])

        # ====================================================
        # MODEL PREDICTIONS
        # ====================================================

        predictions = {}

        predictions["Logistic Regression"] = int(
            logistic_model.predict(news_vector)[0]
        )

        predictions["KNN"] = int(
            knn_model.predict(news_vector)[0]
        )

        predictions["Random Forest"] = int(
            random_forest_model.predict(news_vector)[0]
        )

        predictions["Neural Network"] = int(
            neural_network_model.predict(news_vector)[0]
        )

        # ====================================================
        # CONVERT PREDICTIONS TO LABELS
        # ====================================================

        model_results = {}

        for model_name, prediction in predictions.items():

            if prediction == 1:
                model_results[model_name] = "REAL NEWS"
            else:
                model_results[model_name] = "FAKE NEWS"

        # ====================================================
        # MAJORITY VOTING
        # ====================================================

        fake_votes = list(predictions.values()).count(0)
        real_votes = list(predictions.values()).count(1)

        total_models = len(predictions)

        # Determine final result
        if fake_votes > real_votes:
            final_result = "FAKE NEWS"
            final_class = "fake"

            agreement = round(
                (fake_votes / total_models) * 100
            )

        elif real_votes > fake_votes:
            final_result = "REAL NEWS"
            final_class = "real"

            agreement = round(
                (real_votes / total_models) * 100
            )

        else:
            final_result = "UNCERTAIN"
            final_class = "uncertain"

            agreement = 50

        # ====================================================
        # RESPONSE
        # ====================================================

        return jsonify({

            "success": True,

            "result": final_result,

            "result_class": final_class,

            "agreement": agreement,

            "fake_votes": fake_votes,

            "real_votes": real_votes,

            "total_models": total_models,

            "models": model_results,

            "article_length": len(news_text)

        })

    except Exception as e:

        print("Prediction Error:")
        print(e)

        return jsonify({

            "success": False,

            "message": str(e)

        }), 500


# ============================================================
# RUN APPLICATION
# ============================================================

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
from flask import Flask, request, jsonify
import joblib
import pandas as pd
import os

from src.data_cleaning import clean_data
from src.features import encode_and_scale

app = Flask(__name__)

# ------------------------------
# 🔹 Load model and feature names
# ------------------------------
MODEL_PATH = os.path.join("artifacts", "loan_model.pkl")
FEATURE_PATH = os.path.join("artifacts", "feature_names.pkl")

if os.path.exists(MODEL_PATH) and os.path.exists(FEATURE_PATH):
    model = joblib.load(MODEL_PATH)
    feature_names = joblib.load(FEATURE_PATH)
    print("✅ Model and feature names loaded successfully.")
else:
    model = None
    feature_names = None
    print("⚠️ Model or feature list not found. Please train the model first.")


# ------------------------------
# ✅ Home route
# ------------------------------
@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "🚀 Loan Prediction API is running!"})


# ------------------------------
# 🔮 Prediction route
# ------------------------------
@app.route("/predict", methods=["POST"])
def predict():
    try:
        if not model or not feature_names:
            return jsonify({"error": "Model or feature list unavailable"}), 500

        # 📦 Parse JSON input
        data = request.get_json(force=True)
        df = pd.DataFrame([data])

        # 🧹 Clean the data
        df = clean_data(df)

        # ⚙️ Encode and scale
        df = encode_and_scale(df)

        # 🧩 Align columns with training features
        df = df.reindex(columns=feature_names, fill_value=0)

        # 🧠 Predict
        prediction = model.predict(df)[0]
        result = "Approved" if prediction == 1 else "Rejected"

        # ✅ Return JSON response
        return jsonify({
            "prediction": int(prediction),
            "result": result
        })

    except Exception as e:
        print(f"❌ Error during prediction: {e}")
        return jsonify({"error": str(e)}), 500


# ------------------------------
# 🚀 Run server
# ------------------------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))  # ✅ Required for Render
    app.run(host="0.0.0.0", port=port)



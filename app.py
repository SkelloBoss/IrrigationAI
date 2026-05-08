from flask import Flask, request, jsonify
import pandas as pd
import joblib
import urllib.request
import os

app = Flask(__name__)

MODEL_URL = "https://huggingface.co/MdRifat287/irrigation-ai-model/resolve/main/model.pkl"
MODEL_PATH = "model.pkl"

if not os.path.exists(MODEL_PATH):
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

model = joblib.load(MODEL_PATH)

@app.route("/")
def home():
    return jsonify({"status": "AI Irrigation System Running"})

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json

        required_fields = [
            "crop_type",
            "season",
            "temperature",
            "humidity",
            "soil_moisture",
            "crop_health"
        ]

        for field in required_fields:
            if field not in data:
                return jsonify({"error": f"Missing field: {field}"}), 400

        df = pd.DataFrame([data])

        yield_pred = model.predict(df)[0]

        soil = float(data["soil_moisture"])

        if soil > 85:
            action = "DRAIN WATER"
        elif soil < 40:
            action = "PUMP ON"
        else:
            action = "NO ACTION"

        return jsonify({
            "yield_estimate": float(yield_pred),
            "pump_action": action
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)

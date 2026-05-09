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
    return jsonify({
        "status": "AI Irrigation System Running"
    })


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

        # Normalize text
        data["crop_type"] = data["crop_type"].lower()
        data["season"] = data["season"].lower()
        data["crop_health"] = data["crop_health"].lower()

        df = pd.DataFrame([{
            "crop_type": data["crop_type"],
            "season": data["season"],
            "temperature": float(data["temperature"]),
            "humidity": float(data["humidity"]),
            "soil_moisture": float(data["soil_moisture"]),
            "crop_health": data["crop_health"]
        }])

        # -------------------------
        # AI prediction
        # -------------------------
        yield_percent = float(model.predict(df)[0])

        soil = float(data["soil_moisture"])
        temp = float(data["temperature"])

        # -------------------------
        # Pump decision logic
        # -------------------------
        pump1 = "OFF"   # irrigation
        pump2 = "OFF"   # drainage
        action = "NORMAL"

        if soil < 40 or yield_percent < 60:
            pump1 = "ON"
            action = "IRRIGATION REQUIRED"

        elif soil > 85:
            pump2 = "ON"
            action = "DRAIN WATER"

        if temp > 38:
            pump1 = "ON"
            action = "HIGH TEMPERATURE WATERING"

        return jsonify({
            "crop_type": data["crop_type"],
            "season": data["season"],

            "temperature": data["temperature"],
            "humidity": data["humidity"],
            "soil_moisture": data["soil_moisture"],

            "predicted_yield_percent": round(yield_percent, 2),

            "pump1_irrigation": pump1,
            "pump2_drainage": pump2,

            "action": action
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)

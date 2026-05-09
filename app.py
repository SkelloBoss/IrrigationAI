from flask import Flask, request, jsonify
import pandas as pd
import joblib
import urllib.request
import os

app = Flask(__name__)

# -------------------------
# MODEL SETUP
# -------------------------
MODEL_URL = "https://huggingface.co/MdRifat287/irrigation-ai-model/resolve/main/model.pkl"
MODEL_PATH = "model.pkl"

if not os.path.exists(MODEL_PATH):
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

model = joblib.load(MODEL_PATH)

# -------------------------
# HOME ROUTE
# -------------------------
@app.route("/")
def home():
    return jsonify({
        "status": "AI Irrigation System Running"
    })

# -------------------------
# META DATA (USED BY index.php)
# -------------------------
@app.route("/meta", methods=["GET"])
def meta():
    """
    These must match your training dataset categories
    """
    return jsonify({
        "crop_types": [
            "rice",
            "wheat",
            "corn"
        ],
        "seasons": [
            "summer",
            "winter",
            "monsoon"
        ]
    })

# -------------------------
# AI PREDICTION ENDPOINT
# -------------------------
@app.route("/predict", methods=["POST"])
def predict():

    try:
        data = request.json

        # required fields check
        required_fields = [
            "crop_type",
            "season",
            "temperature",
            "humidity",
            "soil_moisture",
            "rain",
            "crop_health"
        ]

        for field in required_fields:
            if field not in data:
                return jsonify({"error": f"Missing field: {field}"}), 400

        # normalize text
        data["crop_type"] = data["crop_type"].lower()
        data["season"] = data["season"].lower()
        data["crop_health"] = data["crop_health"].lower()

        # -------------------------
        # CREATE INPUT DATAFRAME
        # -------------------------
        df = pd.DataFrame([{
            "crop_type": data["crop_type"],
            "season": data["season"],
            "temperature": float(data["temperature"]),
            "humidity": float(data["humidity"]),
            "soil_moisture": float(data["soil_moisture"]),
            "rain": int(data["rain"]),
            "crop_health": data["crop_health"]
        }])

        # -------------------------
        # AI PREDICTION
        # -------------------------
        yield_percent = float(model.predict(df)[0])

        soil = float(data["soil_moisture"])
        rain = int(data["rain"])

        # -------------------------
        # SMART IRRIGATION LOGIC
        # -------------------------
        pump1 = "OFF"   # irrigation pump
        pump2 = "OFF"   # drainage pump
        action = "NORMAL"

        # irrigation condition
        if soil < 40 and rain == 0:
            pump1 = "ON"
            action = "IRRIGATION REQUIRED"

        # drainage condition
        elif soil > 85 or rain == 1:
            pump2 = "ON"
            action = "DRAIN WATER"

        # extreme condition override
        if float(data["temperature"]) > 38:
            pump1 = "ON"
            action = "HIGH TEMPERATURE IRRIGATION"

        # -------------------------
        # RESPONSE
        # -------------------------
        return jsonify({
            "crop_type": data["crop_type"],
            "season": data["season"],

            "temperature": data["temperature"],
            "humidity": data["humidity"],
            "soil_moisture": data["soil_moisture"],
            "rain": data["rain"],

            "predicted_yield_percent": round(yield_percent, 2),

            "pump1_irrigation": pump1,
            "pump2_drainage": pump2,

            "action": action
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500


# -------------------------
# RUN SERVER
# -------------------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)

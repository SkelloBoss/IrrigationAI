from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load("model.pkl")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    df = pd.DataFrame([data])

    yield_pred = model.predict(df)[0]

    soil = data["soil_moisture"]

    if soil > 85:
        action = "DRAIN WATER"
    elif soil < 40:
        action = "PUMP ON"
    else:
        action = "NO ACTION"

    return jsonify({
        "yield": float(yield_pred),
        "action": action
    })

if __name__ == "__main__":
    app.run()
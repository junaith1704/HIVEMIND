from flask import Flask, request, jsonify
import joblib, subprocess, numpy as np

app = Flask(__name__)

MODEL_PATH = r"C:\SAVE PROJECTS HERE !!\heart_retrain\heart_retrain_models\model.pkl"
SCALER_PATH = r"C:\SAVE PROJECTS HERE !!\heart_retrain\heart_retrain_models\scaler.pkl"

@app.route("/predict", methods=["POST"])
def predict():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    features = np.array([request.json["features"]])
    features_scaled = scaler.transform(features)
    prediction = int(model.predict(features_scaled)[0])
    return jsonify({"prediction": prediction})

@app.route("/retrain", methods=["POST"])
def trigger_retrain():
    subprocess.Popen(["python", r"C:\SAVE PROJECTS HERE !!\heart_retrain\heart_retrain_retrain.py"])
    return jsonify({"status": "retraining started"})

if __name__ == "__main__":
    app.run(port=5000)
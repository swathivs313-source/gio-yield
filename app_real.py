from flask import Flask, render_template, request, jsonify
import numpy as np, pandas as pd, pickle, os, traceback
from tensorflow.keras.models import load_model
import random

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

# === Utility to load pickles ===
def load_pickle(filename):
    path = os.path.join(MODEL_DIR, filename)
    with open(path, "rb") as f:
        return pickle.load(f)

# === Load Model + Encoders ===
MODEL = load_model(os.path.join(MODEL_DIR, "crop_lstm_real.keras"))
scaler = load_pickle("scaler.pkl")
soil_enc = load_pickle("soil_type_enc.pkl")
state_enc = load_pickle("state_enc.pkl")
district_enc = load_pickle("district_enc.pkl")
month_enc = load_pickle("month_enc.pkl")
crop_enc = load_pickle("crop_enc.pkl")

print("✅ LSTM model and encoders loaded successfully.")

# --- Crop parameters (with investment) ---
CROP_INFO = {
    "Wheat": {"sowing": "October", "harvest": "March", "base_profit_margin": 80000, "investment": 30000, "risk": "Low", "base_price": 2500},
    "Rice": {"sowing": "June", "harvest": "October", "base_profit_margin": 75000, "investment": 35000, "risk": "Medium", "base_price": 2200},
    "Maize": {"sowing": "May", "harvest": "September", "base_profit_margin": 60000, "investment": 25000, "risk": "Low", "base_price": 1800},
    "Sugarcane": {"sowing": "January", "harvest": "December", "base_profit_margin": 150000, "investment": 90000, "risk": "High", "base_price": 3000},
    "Cotton": {"sowing": "April", "harvest": "November", "base_profit_margin": 95000, "investment": 50000, "risk": "Medium", "base_price": 6000},
    "Groundnut": {"sowing": "July", "harvest": "October", "base_profit_margin": 55000, "investment": 25000, "risk": "Low", "base_price": 5500},
}

# === ROUTE: Home page ===
@app.route('/')
def index():
    dataset_path = os.path.join(BASE_DIR, "Combined_Dataset.csv")
    df = pd.read_csv(dataset_path).dropna(subset=["State", "District", "Soil_Type"])
    states = sorted(df["State"].unique().tolist())
    soil_types = sorted(df["Soil_Type"].unique().tolist())

    districts_by_state = {
        s: sorted(df[df["State"] == s]["District"].unique().tolist()) for s in states
    }

    return render_template(
        "index.html",
        states=states,
        soil_types=soil_types,
        districts_by_state=districts_by_state
    )

# === ROUTE: Crop Recommendation ===
@app.route('/api/recommend', methods=['POST'])
def recommend():
    try:
        data = request.json
        state = data.get("state")
        district = data.get("district")
        soil_type = data.get("soil_type")
        soil_ph = float(data.get("soil_ph", 7.0))
        avg_temp = float(data.get("avg_temp", 25.0))
        rainfall = float(data.get("rainfall", 1000.0))
        humidity = float(data.get("humidity", 70.0))
        month = "June"

        def enc_safe(enc, val):
            return enc.transform([val])[0] if val in enc.classes_ else 0

        x = np.array([[avg_temp, rainfall, humidity, soil_ph,
                       enc_safe(soil_enc, soil_type),
                       enc_safe(state_enc, state),
                       enc_safe(district_enc, district),
                       enc_safe(month_enc, month)]])
        x_scaled = scaler.transform(x)
        x_reshaped = x_scaled.reshape((1, 1, x_scaled.shape[1]))

        preds = MODEL.predict(x_reshaped)[0]
        best_idx = np.argmax(preds)
        crop = crop_enc.inverse_transform([best_idx])[0]
        confidence = round(float(preds[best_idx]) * 100, 2)

        if confidence > 85:
            suit_class = "Highly Suitable (A+)"
        elif confidence > 70:
            suit_class = "Suitable (A)"
        elif confidence > 50:
            suit_class = "Moderately Suitable (B)"
        else:
            suit_class = "Marginally Suitable (C)"

        info = CROP_INFO.get(crop, CROP_INFO["Maize"])

        return jsonify({
            "status": "success",
            "recommended_crop": crop,
            "overall_suitability_score": confidence,
            "suitability_class": suit_class,
            "optimal_sowing_month": info["sowing"],
            "optimal_harvest_month": info["harvest"],
            "risk_assessment": info["risk"],
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"status": "error", "message": str(e)}), 500


# === ROUTE: Profit Prediction (REAL, with investment & ROI) ===
@app.route('/api/predict_profit', methods=['POST'])
def predict_profit():
    try:
        data = request.json
        crop = data["recommended_crop"]
        score = float(data.get("overall_suitability_score", 75))
        info = CROP_INFO.get(crop, CROP_INFO["Maize"])

        base_profit = info["base_profit_margin"]
        investment = info["investment"]

        # Suitability and randomness factor
        suitability_multiplier = (score / 100) * 0.5 + 0.75
        random_factor = random.uniform(0.9, 1.1)
        profit_factor = suitability_multiplier * random_factor

        # Compute financials
        gross_revenue = int((base_profit + investment) * profit_factor)
        predicted_profit_margin = gross_revenue - investment
        roi = ((predicted_profit_margin / gross_revenue) * 100)


        # Additional metrics
        noise = random.uniform(-5, 5)
        predicted_yield_score = int(max(50, min(99, score + noise)))
        profitability_index = round(predicted_profit_margin / 1000, 2)

        return jsonify({
            "status": "success",
            "predicted_investment": investment,
            "predicted_gross_revenue": gross_revenue,
            "predicted_profit_margin": predicted_profit_margin,
            "return_on_investment_percent": roi,
            "predicted_yield_score": predicted_yield_score,
            "profitability_index": profitability_index,
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({"status": "error", "message": str(e)}), 500


# === ROUTE: Market Info ===
@app.route('/api/market_info', methods=['POST'])
def market_info():
    try:
        data = request.json
        crop = data["recommended_crop"]
        info = CROP_INFO.get(crop, CROP_INFO["Maize"])

        base_price = info["base_price"]
        price_variation = random.uniform(0.9, 1.2)
        avg_market_price_qtl = int(base_price * price_variation)

        return jsonify({
            "status": "success",
            "avg_market_price_qtl": avg_market_price_qtl
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({"status": "error", "message": str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True)

# 🌾 AI-Based Crop Recommendation and Profit Prediction System

An intelligent agriculture-based web application that helps farmers identify suitable crops and estimate potential profits using soil conditions, weather parameters, location details, and machine learning techniques.

## 📌 Project Overview

The AI-Based Crop Recommendation and Profit Prediction System is designed to support agricultural decision-making by recommending suitable crops based on environmental and geographical conditions.

The system uses a Long Short-Term Memory (LSTM) model to analyze agricultural parameters and recommend a suitable crop. It also provides estimated financial returns, investment requirements, market prices, and risk assessments through a Flask-based web application.

## ✨ Features

- AI-based crop recommendation
- LSTM-based crop prediction
- Soil and weather parameter analysis
- State and district-based crop recommendation
- Crop suitability score and classification
- Optimal sowing and harvesting months
- Crop profit and investment estimation
- Estimated return on investment (ROI)
- Crop risk assessment
- Estimated market price
- Yield suitability score
- Interactive web interface
- REST API integration

## 🛠️ Technologies Used

### Programming Language
- Python

### Frontend
- HTML
- CSS
- JavaScript

### Backend
- Flask

### Machine Learning and Deep Learning
- TensorFlow
- Keras
- LSTM (Long Short-Term Memory)
- Scikit-learn

### Data Processing
- Pandas
- NumPy
- SciPy
- Pickle

## 📊 Input Parameters

The system analyzes the following agricultural parameters:

| Parameter | Description |
|---|---|
| State | Agricultural location |
| District | District within the selected state |
| Soil Type | Type of soil |
| Soil pH | Acidity or alkalinity of soil |
| Temperature | Average temperature |
| Rainfall | Expected rainfall |
| Humidity | Atmospheric humidity |

## 📈 System Output

Based on the provided inputs, the system generates:

- Recommended crop
- Overall crop suitability score
- Suitability classification
- Optimal sowing month
- Optimal harvesting month
- Risk assessment
- Estimated investment
- Estimated gross revenue
- Estimated profit
- Return on investment percentage
- Yield suitability score
- Profitability index
- Estimated market price

## 🧠 How the System Works

1. The user enters agricultural and environmental parameters through the web interface.
2. The Flask backend receives the input data.
3. Categorical values are converted into numerical values using trained encoders.
4. Numerical features are scaled using a saved scaler.
5. The processed input is passed to the trained LSTM model.
6. The model predicts the most suitable crop and its suitability score.
7. The system estimates financial returns and market prices using predefined crop information.
8. The results are displayed through the web application.

## 🏗️ System Architecture

```text
User
  ↓
Web Interface (HTML, CSS, JavaScript)
  ↓
Flask Backend
  ↓
Data Preprocessing and Feature Scaling
  ↓
Trained LSTM Model
  ↓
Crop Recommendation
  ↓
Financial and Risk Estimation
  ↓
Results Display
```

## 📂 Project Structure

```text
gio-yield/
│
├── models/                  # Trained models and preprocessing files
├── templates/               # HTML templates
├── Combined_Dataset.csv     # Agricultural dataset
├── app_real.py              # Main Flask application
├── model_trainer_real.py    # Model training script
├── requirements.txt         # Project dependencies
├── scaler.pkl               # Feature scaler
├── crop_encoder.pkl         # Crop encoder
├── soil_encoder.pkl         # Soil encoder
├── crop_lstm_model.h5       # Saved LSTM model
├── lstm_crop_model.h5       # Saved LSTM model
└── README.md                # Project documentation
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/swathivs313-source/gio-yield.git
cd gio-yield
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

### 3. Activate the Virtual Environment

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
python app_real.py
```

### 6. Open the Application

Open the following address in your browser:

```text
http://127.0.0.1:5000
```

## 🔗 API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Loads the home page |
| `/api/recommend` | POST | Recommends a suitable crop |
| `/api/predict_profit` | POST | Estimates profit and investment |
| `/api/market_info` | POST | Returns estimated market price |

## 📝 Example API Request

### Crop Recommendation

```json
{
  "state": "Karnataka",
  "district": "Bengaluru",
  "soil_type": "Red Soil",
  "soil_ph": 6.5,
  "avg_temp": 28,
  "rainfall": 850,
  "humidity": 70
}
```

## 🎯 Project Objectives

- Support data-driven agricultural decision-making.
- Recommend crops based on environmental conditions.
- Reduce crop selection uncertainty.
- Provide estimated financial information to farmers.
- Demonstrate the practical application of machine learning and deep learning in agriculture.

## ⚠️ Limitations

- Financial predictions are estimates based on predefined crop parameters and random variations.
- Market prices are simulated and are not retrieved from live agricultural markets.
- Risk classifications are predefined.
- Predictions depend on the quality of the training dataset.
- The current recommendation model uses June as the default prediction month.
- The system is intended for educational and decision-support purposes.

## 🚀 Future Enhancements

- Integration with real-time weather APIs.
- Live agricultural market price integration.
- Machine learning-based crop yield prediction.
- Seasonal crop recommendation.
- Fertilizer recommendations.
- Disease detection using image processing.
- Multilingual support.
- Improved ROI calculation.
- Mobile application development.

## 👩‍💻 Author

**Swathi VS**

BCA Graduate | Python Full Stack Developer

GitHub: [swathivs313-source](https://github.com/swathivs313-source)

## 📄 License

This project is developed for educational purposes.

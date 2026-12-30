import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical
import pickle, os

# === Load Combined Dataset ===
df = pd.read_csv("Combined_Dataset.csv")
df = df.dropna(subset=["Crop"])

# === Encode categorical features ===
encoders = {}
for col in ["Soil_Type", "State", "District", "Month", "Crop"]:
    le = LabelEncoder()
    df[col + "_Enc"] = le.fit_transform(df[col])
    encoders[col] = le

# === Prepare features and target ===
features = [
    "Avg_Temp_C", "Rainfall_mm", "Humidity_pct", "Soil_pH",
    "Soil_Type_Enc", "State_Enc", "District_Enc", "Month_Enc"
]
X = df[features].values
y = df["Crop_Enc"].values

# === Normalize ===
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)
X_reshaped = X_scaled.reshape((X_scaled.shape[0], 1, X_scaled.shape[1]))
y_cat = to_categorical(y)

# === Split data ===
X_train, X_test, y_train, y_test = train_test_split(
    X_reshaped, y_cat, test_size=0.2, random_state=42
)

# === Build LSTM ===
model = Sequential([
    LSTM(64, input_shape=(1, X_train.shape[2]), return_sequences=False),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dense(y_cat.shape[1], activation='softmax')
])

model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=15, batch_size=32, validation_split=0.1, verbose=1)

# === Evaluate ===
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"✅ LSTM Model Accuracy: {acc:.2f}")

# === Save model and encoders ===
os.makedirs("models", exist_ok=True)
model.save("models/crop_lstm_real.keras")
with open("models/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
for name, le in encoders.items():
    with open(f"models/{name.lower()}_enc.pkl", "wb") as f:
        pickle.dump(le, f)

print("✅ LSTM model & encoders saved in /models/")

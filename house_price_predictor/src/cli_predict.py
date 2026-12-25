# src/cli_predict.py

import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import PolynomialFeatures

# Load model and scaler
model = joblib.load("models/house_price_model.pkl")
scaler = joblib.load("models/scaler.pkl")

# Create the same polynomial transformer used during training
poly = PolynomialFeatures(degree=2, include_bias=False)

print("\n🏠 House Price Prediction CLI")
print("Enter feature values (or type 'exit' to quit):\n")

while True:
    try:
        size = input("Size (sqm): ")
        if size.lower() == "exit":
            break

        bedrooms = input("Bedrooms: ")
        if bedrooms.lower() == "exit":
            break

        location_score = input("Location Score (1–10): ")
        if location_score.lower() == "exit":
            break

        # Input as DataFrame (prevents warning)
        features_dict = {
            "size_sqm": [float(size)],
            "bedrooms": [float(bedrooms)],
            "location_score": [float(location_score)]
        }
        features_df = pd.DataFrame(features_dict)

        # Scale and transform
        features_scaled = scaler.transform(features_df)
        features_poly = poly.fit_transform(features_scaled)

        # Predict
        prediction = model.predict(features_poly)
        print(f"\n💰 Estimated Price: ${prediction[0]:,.2f}\n")

    except Exception as e:
        print(f"⚠️ Error: {e}\nPlease enter valid numeric input.")

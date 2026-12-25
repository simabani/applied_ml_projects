# src/save_model.py

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, PolynomialFeatures

# Load original data
df = pd.read_csv("data/housing_data.csv")
X = df[["size_sqm", "bedrooms", "location_score"]]
y = df["price"]

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Polynomial features (degree 2 as used before)
poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly.fit_transform(X_scaled)

# Train model
model = LinearRegression()
model.fit(X_poly, y)

# Save model and scaler
joblib.dump(model, "models/house_price_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")

print("✅ Model and scaler saved in 'models/' folder.")

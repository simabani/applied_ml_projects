# src/scale_features.py

import pandas as pd
from sklearn.preprocessing import StandardScaler

# Load data
df = pd.read_csv("data/housing_data.csv")
X = df[["size_sqm", "bedrooms", "location_score"]]

# Initialize and fit scaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Convert back to DataFrame for inspection
X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)

# Save the scaled features to disk (optional)
X_scaled_df.to_csv("data/housing_scaled.csv", index=False)

print("✅ Features scaled and saved to data/housing_scaled.csv")
print("\n📊 Preview:\n")
print(X_scaled_df.head())

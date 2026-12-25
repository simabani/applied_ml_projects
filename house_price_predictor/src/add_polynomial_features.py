# src/add_polynomial_features.py

import pandas as pd
from sklearn.preprocessing import StandardScaler, PolynomialFeatures

# Load original data
df = pd.read_csv("data/housing_data.csv")
X = df[["size_sqm", "bedrooms", "location_score"]]

# Scale features before applying polynomial transformation
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply polynomial features (degree=2)
poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly.fit_transform(X_scaled)

# Convert to DataFrame for inspection
poly_feature_names = poly.get_feature_names_out(X.columns)
X_poly_df = pd.DataFrame(X_poly, columns=poly_feature_names)

# Save to disk (optional)
X_poly_df.to_csv("data/housing_poly.csv", index=False)

print("✅ Polynomial features added and saved to data/housing_poly.csv")
print("\n📊 New feature columns:\n")
print(X_poly_df.columns)


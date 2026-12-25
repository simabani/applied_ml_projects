import pandas as pd
import numpy as np

# Set seed for reproducibility
np.random.seed(42)

# Generate 100 sample rows
num_samples = 100
size_sqm = np.random.normal(loc=80, scale=20, size=num_samples).clip(30, 150)
bedrooms = np.random.randint(1, 5, size=num_samples)
location_score = np.random.uniform(1.0, 10.0, size=num_samples)

# Simulate price (linear combination + noise)
price = (
    size_sqm * 3000 +
    bedrooms * 50000 +
    location_score * 10000 +
    np.random.normal(0, 20000, size=num_samples)
)

# Build dataframe
df = pd.DataFrame({
    "size_sqm": size_sqm,
    "bedrooms": bedrooms,
    "location_score": location_score,
    "price": price
})

# Save to CSV
df.to_csv("data/housing_data.csv", index=False)
print("✅ Dummy housing dataset generated: data/housing_data.csv")

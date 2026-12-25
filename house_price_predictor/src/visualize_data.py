import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/housing_data.csv")

# Set style
sns.set(style="whitegrid", palette="muted", font_scale=1.1)

# Create pairplots
sns.pairplot(df, kind="reg", diag_kind="kde")

# Show all plots
plt.suptitle("Feature Relationships with Price", fontsize=16, y=1.02)
plt.tight_layout()
plt.show()


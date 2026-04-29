import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# -----------------------------
# 1. LOAD DATASET
# -----------------------------
df = pd.read_csv("dataset.csv")
df.columns = df.columns.str.strip()

# -----------------------------
# 2. CHECK REQUIRED COLUMNS
# -----------------------------
required_cols = [
    "Price",
    "Area",
    "Location",
    "No. of Bedrooms",
    "CarParking",
    "24X7Security",
    "Resale",
    "LiftAvailable"
]

for col in required_cols:
    if col not in df.columns:
        raise ValueError(f"Missing required column: {col}")

# -----------------------------
# 3. CREATE REAL FURNISHED STATUS
# -----------------------------
# Use real dataset columns instead of random Furnishing
# If Sofa or DiningTable exists, create FurnishedStatus
if "Sofa" in df.columns and "DiningTable" in df.columns:
    df["FurnishedStatus"] = ((df["Sofa"] == 1) | (df["DiningTable"] == 1)).astype(int)
elif "Sofa" in df.columns:
    df["FurnishedStatus"] = (df["Sofa"] == 1).astype(int)
elif "DiningTable" in df.columns:
    df["FurnishedStatus"] = (df["DiningTable"] == 1).astype(int)
else:
    raise ValueError("Neither 'Sofa' nor 'DiningTable' column found in dataset.")

# -----------------------------
# 4. SELECT FINAL COLUMNS
# -----------------------------
df = df[
    [
        "Price",
        "Area",
        "Location",
        "No. of Bedrooms",
        "CarParking",
        "24X7Security",
        "Resale",
        "LiftAvailable",
        "FurnishedStatus"
    ]
].copy()

# -----------------------------
# 5. CLEAN DATA
# -----------------------------
df = df.dropna()
df = df.drop_duplicates()

# Optional: remove extreme outliers
df = df[df["Price"] < df["Price"].quantile(0.99)]
df = df[df["Area"] < df["Area"].quantile(0.99)]

# Convert price to lakhs
df["Price"] = df["Price"] / 100000

# -----------------------------
# 6. FEATURES AND TARGET
# -----------------------------
X = df[
    [
        "Area",
        "Location",
        "No. of Bedrooms",
        "CarParking",
        "24X7Security",
        "Resale",
        "LiftAvailable",
        "FurnishedStatus"
    ]
]
y = df["Price"]

# -----------------------------
# 7. TRAIN / TEST SPLIT
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# 8. PREPROCESSING
# -----------------------------
numeric_features = [
    "Area",
    "No. of Bedrooms",
    "CarParking",
    "24X7Security",
    "Resale",
    "LiftAvailable",
    "FurnishedStatus"
]

categorical_features = ["Location"]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

# -----------------------------
# 9. MODEL PIPELINE
# -----------------------------
model_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", LinearRegression())
    ]
)

# -----------------------------
# 10. TRAIN MODEL
# -----------------------------
model_pipeline.fit(X_train, y_train)

# -----------------------------
# 11. EVALUATE MODEL
# -----------------------------
y_pred = model_pipeline.predict(X_test)

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

# Convert R² to %
r2_percent = r2 * 100

print("\n📊 MODEL PERFORMANCE")
print("Accuracy (R²):", round(r2_percent, 2), "%")
print("MAE:", round(mae, 2))
print("MSE:", round(mse, 2))
print("RMSE:", round(rmse, 2))


# -----------------------------
# 12. SAVE MODEL
# -----------------------------
with open("model.pkl", "wb") as f:
    pickle.dump(model_pipeline, f)

print("\n✅ Model trained and saved successfully as model.pkl")
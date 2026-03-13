import os
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

from src.preprocessing import load_data, preprocess_data, split_features_target
import pandas as pd

# Load dataset
df = load_data("data/raw/car.csv")

# Preprocess
df = preprocess_data(df)

# Split features and target
X, y = split_features_target(df)

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = RandomForestRegressor(n_estimators=100)

model.fit(X_train, y_train)

# Prediction
pred = model.predict(X_test)

score = r2_score(y_test, pred)

print("R2 Score:", score)

# Save model
pickle.dump(model, open("models/car_price_model.pkl", "wb"))

print("Model saved successfully!")

# Create results folder if it doesn't exist
os.makedirs("results", exist_ok=True)

with open("results/model_metrics.txt", "w") as f:
    f.write(f"Model: RandomForestRegressor\n")
    f.write(f"R2 Score: {score}\n")

    results_df = pd.DataFrame({
    "Actual Price": y_test,
    "Predicted Price": pred
})

results_df.to_csv("results/predictions.csv", index=False)
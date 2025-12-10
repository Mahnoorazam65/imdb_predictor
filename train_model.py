# train_model.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib

# ----------------------------
# Step 1: Load dataset
# ----------------------------
df = pd.read_csv("movie_metadata.csv.zip", compression='zip')

## Only use duration and budget
X = df[['duration', 'budget']].fillna(0)
y = df['imdb_score']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# Test performance
y_pred = rf_model.predict(X_test)
print("MAE:", mean_absolute_error(y_test, y_pred))
from math import sqrt
rmse = sqrt(mean_squared_error(y_test, y_pred))
print("RMSE:", rmse)


# Save the simple model
joblib.dump(rf_model, "imdb_model_simple.pkl")
print("Model saved as imdb_model_simple.pkl")



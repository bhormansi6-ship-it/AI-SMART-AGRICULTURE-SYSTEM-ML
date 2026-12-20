"""Module 3: Yield Prediction (Regression)"""
import os
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

df = pd.read_csv("data/crop_production.csv")
df.columns = df.columns.str.strip()
df = df.dropna(subset=["State_Name", "Season", "Crop", "Crop_Year", "Area", "Production"])
for col in ["State_Name", "Season", "Crop"]:
    df[col] = df[col].str.strip()
df = df[df["Area"] > 0]
#Coconut records were removed because their production unit is different (number of nuts instead of tonnes).
df = df[df["Crop"] != "Coconut"]
# Target: Yield = Production / Area
df["Yield"] = df["Production"] / df["Area"]
#Extremely unusual values (outliers) were removed separately for each crop.
limit = df.groupby("Crop")["Yield"].transform(lambda s: s.quantile(0.99))
df = df[df["Yield"] <= limit]

cat = ["State_Name", "Season", "Crop"]
num = ["Crop_Year", "Area"]
X, y = df[cat + num], df["Yield"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#**Converted text values into numerical values using encoding.**
prep = ColumnTransformer(
    [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat), ("no_area", "drop", ["Area"])],
    remainder="passthrough")
model = Pipeline([
    ("prep", prep),
    ("rf", RandomForestRegressor(n_estimators=50, min_samples_leaf=3,
                                 n_jobs=-1, random_state=42))])
model.fit(X_train, y_train)
pred = model.predict(X_test)
print("MAE:", mean_absolute_error(y_test, pred))
print("R2 :", r2_score(y_test, pred))

os.makedirs("models", exist_ok=True)
options = {c: sorted(df[c].unique().tolist()) for c in cat}
options["combos"] = df[cat].drop_duplicates()
joblib.dump({"model": model, "options": options}, "models/yield.pkl", compress=3)

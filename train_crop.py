"""Module 1: Crop Recommendation (Classification)"""
import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

#Load the data
df = pd.read_csv("data/Crop_recommendation.csv")
#2. Data Cleaning: Remove missing and duplicate rows.
df = df.dropna().drop_duplicates()
#3. X = Input (Features), y = Output (Target).
X = df[["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]]
y = df["label"]
# 4. 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
#**5. Train the Model.**
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
#**6. Test the Model.**
pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred))
#**7. Save the Model.**
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/crop.pkl")

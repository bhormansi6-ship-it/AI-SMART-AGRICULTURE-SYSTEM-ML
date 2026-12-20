"""Module 4: Smart Agriculture Dashboard (run: streamlit run app.py)"""
import json
import os
import sqlite3
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image, ImageOps

st.set_page_config(page_title="Smart Agriculture", page_icon="🌾", layout="wide")

def db():
    con = sqlite3.connect("history.db")
    con.execute("CREATE TABLE IF NOT EXISTS history(time TEXT, module TEXT, input TEXT, result TEXT)")
    return con

def save(module, inputs, result):
    con = db()
    with con:
        con.execute("INSERT INTO history VALUES(?,?,?,?)",
                    (datetime.now().strftime("%Y-%m-%d %H:%M"), module,
                     json.dumps(inputs), result))
    con.close()

def need(path, script):
    if not os.path.exists(path):
        st.warning(f"Train the model first: python {script}")
        st.stop()

@st.cache_resource
def load_pkl(path):
    return joblib.load(path)

@st.cache_resource
def load_cnn():
    import tensorflow as tf
    with open("models/classes.json") as f:
        return tf.keras.models.load_model("models/disease.keras"), json.load(f)

def advice(name):
    n = name.lower()
    if "healthy" in n:
        return "The leaf looks healthy. Keep monitoring regularly."
    if "virus" in n:
        return "Isolate affected plants and watch for insects that spread the disease."
    if "bacteria" in n:
        return "Remove affected parts and avoid wetting the leaves."
    return "Remove affected leaves and improve airflow. Ask an agriculture expert about treatment."

st.title("🌾 AI Smart Agriculture System")
page = st.sidebar.radio("Module", ["Crop Recommendation", "Disease Detection", "Yield Prediction", "Dashboard"])

if page == "Crop Recommendation":
    need("models/crop.pkl", "train_crop.py")
    fields = {"N": (0, 140, 50), "P": (0, 145, 50), "K": (0, 205, 50),
              "temperature": (0, 50, 25), "humidity": (0, 100, 70),
              "ph": (0, 14, 6), "rainfall": (0, 300, 100)}
    labels = {"N": "Nitrogen (N)", "P": "Phosphorus (P)", "K": "Potassium (K)",
              "temperature": "Temperature (°C)", "humidity": "Humidity (%)",
              "ph": "Soil pH", "rainfall": "Rainfall (mm)"}
    vals = {k: st.slider(labels[k], float(a), float(b), float(c)) for k, (a, b, c) in fields.items()}
    if st.button("Recommend Crop"):
        m = load_pkl("models/crop.pkl")
        probs = m.predict_proba(pd.DataFrame([vals]))[0]
        top = pd.DataFrame({"Crop": m.classes_, "score": probs * 100}).nlargest(3, "score")
        best = str(top.iloc[0]["Crop"])
        st.success(f"Recommended crop: {best}")
        st.plotly_chart(px.bar(top, x="Crop", y="score"))
        save("Crop", vals, best)

elif page == "Disease Detection":
    need("models/disease.keras", "train_disease.py")
    file = st.file_uploader("Upload leaf photo", type=["jpg", "jpeg", "png"])
    if file:
        img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
        st.image(img, width=300)
        if st.button("Check Disease"):
            model, classes = load_cnn()
            x = np.array(img.resize((224, 224)), dtype="float32")[None]
            p = model.predict(x)[0]
            i = int(p.argmax())
            st.success(f"{classes[i]} (confidence {p[i]:.0%})")
            if p[i] < 0.7:
                st.warning("Low confidence. Take a clearer photo or consult an expert.")
            else:
                st.info(advice(classes[i]))
            save("Disease", {"file": file.name}, classes[i])

elif page == "Yield Prediction":
    need("models/yield.pkl", "train_yield.py")
    bundle = load_pkl("models/yield.pkl")
    combos = bundle["options"]["combos"]
    state = st.selectbox("State", bundle["options"]["State_Name"])
    f = combos[combos["State_Name"] == state]
    season = st.selectbox("Season", sorted(f["Season"].unique()))
    crop = st.selectbox("Crop", sorted(f[f["Season"] == season]["Crop"].unique()))
    year = st.number_input("Year", 1997, 2035, 2015)
    area = st.number_input("Area (hectare)", min_value=0.1, value=1.0)
    st.caption("The model uses old data, so predictions for later years are less reliable.")
    if st.button("Predict Yield"):
        row = {"State_Name": state, "Season": season, "Crop": crop,
               "Crop_Year": year, "Area": area}
        y = bundle["model"].predict(pd.DataFrame([row]))[0]
        st.success(f"Yield: {y:.2f} per hectare | Total production: {y * area:.2f}")
        st.caption("Units follow the dataset (usually tonnes; cotton may be in bales).")
        save("Yield", row, f"{crop}: {y:.2f}")

else:
    con = db()
    h = pd.read_sql("SELECT * FROM history ORDER BY time DESC", con)
    con.close()
    if h.empty:
        st.info("No predictions yet.")
    else:
        for col, name in zip(st.columns(3), ["Crop", "Disease", "Yield"]):
            col.metric(name, int((h["module"] == name).sum()))
        counts = h["module"].value_counts().reset_index()
        st.plotly_chart(px.pie(counts, names="module", values="count"))
        results = h[h["module"] != "Yield"]["result"].value_counts().reset_index()
        st.plotly_chart(px.bar(results, x="result", y="count"))
        st.dataframe(h)
        st.download_button("CSV Report", h.to_csv(index=False).encode("utf-8-sig"), "report.csv")

import streamlit as st
import cv2
import numpy as np
import time
import os
from collections import deque
from tensorflow.keras.models import load_model
import pandas as pd

# ---------------- PAGE CONFIG ----------------
st.set_page_config(layout="wide", page_title="RoadSafety AI")

# ---------------- DARK UI ----------------
st.markdown("""
<style>
body {background-color:#0e1117;}
.block-container {padding-top:1rem;}
.metric-box {
    background: #1c1f26;
    padding:15px;
    border-radius:12px;
    text-align:center;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------
MODEL_PATH = "driver_model.h5"

if not os.path.exists(MODEL_PATH):
    st.error("Model not found!")
    st.stop()

model = load_model(MODEL_PATH)

classes = [
    "Safe Driving","Texting","Talking Phone","Drinking",
    "Reaching Behind","Hair & Makeup","Talking Passenger",
    "Operating Radio","Looking Down","Looking Side"
]

# ---------------- SESSION ----------------
if "buffer" not in st.session_state:
    st.session_state.buffer = deque(maxlen=6)

if "safe" not in st.session_state:
    st.session_state.safe = 0

if "danger" not in st.session_state:
    st.session_state.danger = 0

if "history" not in st.session_state:
    st.session_state.history = []

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.title("🚗 RoadSafety AI")
    st.markdown("### Navigation")
    st.write("📊 Dashboard")
    st.write("📁 Reports")
    st.write("📷 Cameras")
    st.write("⚙ Settings")
    st.success("🟢 System Active")

# ---------------- HEADER ----------------
st.markdown("<h1 style='color:#00BFFF;'>🚗 RoadSafety AI Dashboard</h1>", unsafe_allow_html=True)

# ---------------- TOP METRICS ----------------
c1, c2, c3, c4 = st.columns(4)

c1.markdown(f'<div class="metric-box">👤 Drivers<br><h2>1</h2></div>', unsafe_allow_html=True)
c2.markdown(f'<div class="metric-box">⚠ Incidents<br><h2>{st.session_state.danger}</h2></div>', unsafe_allow_html=True)
c3.markdown(f'<div class="metric-box">🚨 Alerts<br><h2>{st.session_state.danger}</h2></div>', unsafe_allow_html=True)
c4.markdown(f'<div class="metric-box">✅ Safe Frames<br><h2>{st.session_state.safe}</h2></div>', unsafe_allow_html=True)

st.markdown("---")

# ---------------- MAIN LAYOUT ----------------
left, right = st.columns([3,1])
frame_placeholder = left.empty()

# ---------------- CAMERA ----------------
cap = cv2.VideoCapture(0)

# ---------------- LOOP ----------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    img = cv2.resize(frame, (224,224))/255.0
    img = np.reshape(img, (1,224,224,3))

    pred = model.predict(img, verbose=0)
    conf = np.max(pred)
    idx = np.argmax(pred)

    # ---- CONFIDENCE FILTER ----
    if conf < 0.80:
        idx = 0

    # ---- SMOOTHING ----
    st.session_state.buffer.append(idx)
    idx = max(set(st.session_state.buffer), key=st.session_state.buffer.count)

    label = classes[idx]

    # ---- STATUS ----
    if idx == 0:
        status = "SAFE"
        color = (0,255,0)
        st.session_state.safe += 1
    else:
        status = "DANGER"
        color = (0,0,255)
        st.session_state.danger += 1

    # ---- SAVE HISTORY ----
    st.session_state.history.append(label)

    # ---- DRAW ----
    cv2.rectangle(frame,(0,0),(450,60),color,-1)
    cv2.putText(frame,f"{label} ({conf:.2f})",(20,40),
                cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,255),2)

    frame_placeholder.image(frame, channels="BGR")

    # ---------------- RIGHT PANEL ----------------
    with right:
        st.markdown("## 🚨 Live Alerts")

        if status == "SAFE":
            st.success("✅ Safe Driving")
        else:
            st.error("⚠ Dangerous Driving")

        st.metric("Confidence", f"{conf:.2f}")
        st.metric("Danger Events", st.session_state.danger)
        st.metric("Safe Frames", st.session_state.safe)

        st.markdown("### 📌 Current Activity")
        st.info(label)

        st.markdown("### 📜 Recent Events")
        for item in st.session_state.history[-5:][::-1]:
            st.write("•", item)

    # ---------------- CHART ----------------
    if len(st.session_state.history) > 10:
        df = pd.Series(st.session_state.history).value_counts()
        st.bar_chart(df)

    time.sleep(0.03)
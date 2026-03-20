from flask import Flask, Response, jsonify
from flask_cors import CORS
import cv2
import numpy as np
from tensorflow.keras.models import load_model
import time

app = Flask(__name__)
CORS(app)

# ---------- LOAD MODEL ----------
model = load_model("../driver_model.h5")

labels = [
    "Safe Driving",
    "Texting",
    "Talking on Phone",
    "Reaching Behind",
    "Drinking",
    "Hair & Makeup",
    "Operating Radio"
]

# ---------- GLOBAL STATS ----------
stats = {
    "drivers": 2,
    "incidents": 0,
    "alerts": 0,
    "risk": "Low"
}

current_alert = "Safe Driving"

# ---------- CAMERA ----------
cap = cv2.VideoCapture(0)

def generate_frames():
    global current_alert, stats

    while True:
        success, frame = cap.read()
        if not success:
            break

        # ---------- FIX CAMERA ----------
        frame = cv2.resize(frame, (640, 480))
        frame = cv2.flip(frame, 1)

        h, w, _ = frame.shape
        frame = frame[:, int(w*0.2):int(w*0.8)]

        # ---------- MODEL INPUT ----------
        img = cv2.resize(frame, (224, 224))
        img = img / 255.0
        img = np.reshape(img, (1, 224, 224, 3))

        # ---------- PREDICTION ----------
        pred = model.predict(img, verbose=0)
        confidence = np.max(pred)
        label_index = np.argmax(pred)
        label = labels[label_index]

        # ---------- STABILITY ----------
        if confidence < 0.6:
            label = "Safe Driving"

        current_alert = label

        # ---------- UPDATE STATS ----------
        if label != "Safe Driving":
            stats["incidents"] += 1
            stats["alerts"] += 1
            stats["risk"] = "High"
        else:
            stats["risk"] = "Low"

        # ---------- DRAW ----------
        color = (0, 255, 0) if label == "Safe Driving" else (0, 0, 255)

        cv2.putText(frame, f"{label} ({confidence:.2f})",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    color,
                    2)

        # ---------- STREAM ----------
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


# ---------- VIDEO STREAM ----------
@app.route('/video')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


# ---------- ALERT API ----------
@app.route('/alert')
def alert():
    return jsonify({
        "alert": current_alert,
        "stats": stats
    })


# ---------- RUN ----------
if __name__ == "__main__":
    app.run(port=5001, debug=True)
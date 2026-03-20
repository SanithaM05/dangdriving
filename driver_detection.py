import cv2
import numpy as np
from tensorflow.keras.models import load_model
import os
import time

# Load trained model
model = load_model("driver_model.h5")

# Class labels
classes = ['Safe Driving',
           'Texting Right',
           'Talking Phone Right',
           'Texting Left',
           'Talking Phone Left',
           'Operating Radio',
           'Drinking',
           'Reaching Behind',
           'Hair & Makeup',
           'Talking to Passenger']

cap = cv2.VideoCapture(0)

# Prevent continuous alert
last_alert_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Preprocess
    img = cv2.resize(frame, (224,224))
    img = img / 255.0
    img = np.reshape(img, (1,224,224,3))

    # Prediction
    prediction = model.predict(img)
    confidence = np.max(prediction)
    class_index = np.argmax(prediction)

    # Balanced threshold
    threshold = 0.5

    if confidence > threshold:
        label = classes[class_index]
    else:
        label = "Safe Driving"
        class_index = 0

    # Display label + confidence
    cv2.putText(frame,
                f"{label} ({confidence:.2f})",
                (50,50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,255,0),
                2)

    # 🚨 Dangerous condition
    if class_index != 0 and confidence > threshold:
        cv2.putText(frame,
                    "⚠️ DANGEROUS DRIVING",
                    (50,100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0,0,255),
                    3)

        current_time = time.time()

        # Play sound every 3 seconds
        if current_time - last_alert_time > 3:
            os.system("afplay alert.mp3")  # Mac sound
            last_alert_time = current_time

            # Save evidence image
            filename = f"evidence_{int(current_time)}.jpg"
            cv2.imwrite(filename, frame)

    cv2.imshow("Driver Behavior Detection", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model

# =========================
# LOAD TRAINED MODEL
# =========================

model = load_model("best_boredom_detector.h5")

# =========================
# MEDIAPIPE FACE DETECTION
# =========================

mp_face_detection = mp.solutions.face_detection

face_detector = mp_face_detection.FaceDetection(
    model_selection=0,
    min_detection_confidence=0.5
)

# =========================
# START WEBCAM
# =========================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Could not open webcam")
    exit()

# =========================
# REALTIME LOOP
# =========================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Flip for mirror effect
    frame = cv2.flip(frame, 1)

    # Convert to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect faces
    results = face_detector.process(rgb_frame)

    if results.detections:

        for detection in results.detections:

            bbox = detection.location_data.relative_bounding_box

            h, w, _ = frame.shape

            x = int(bbox.xmin * w)
            y = int(bbox.ymin * h)

            width = int(bbox.width * w)
            height = int(bbox.height * h)

            # Prevent negatives
            x = max(0, x)
            y = max(0, y)

            # Crop face
            face = frame[y:y + height, x:x + width]

            if face.size == 0:
                continue

            # =========================
            # PREPROCESS FOR MODEL
            # =========================

            face = cv2.resize(face, (224, 224))

            face = face.astype("float32") / 255.0

            face = np.expand_dims(face, axis=0)

            # =========================
            # PREDICTION
            # =========================

            prediction = model.predict(face, verbose=0)[0][0]

            # Binary classification
            if prediction > 0.5:
                label = "BORED"
                color = (0, 0, 255)
            else:
                label = "NOT BORED"
                color = (0, 255, 0)

            confidence = round(float(prediction), 2)

            # =========================
            # DRAW RESULTS
            # =========================

            cv2.rectangle(
                frame,
                (x, y),
                (x + width, y + height),
                color,
                2
            )

            cv2.putText(
                frame,
                f"{label}: {confidence}",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

    # =========================
    # SHOW WINDOW
    # =========================

    cv2.imshow("Boredom Detection", frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# =========================
# CLEANUP
# =========================

cap.release()
cv2.destroyAllWindows()
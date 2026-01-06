import numpy as np
import cv2
import pandas as pd
import threading
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D

# =========================
# GLOBAL STATE
# =========================
capture_now = False
freeze_frame = False
last_frame = None
show_text = [4]  # Neutral default
frame_count = 0

# =========================
# FACE + EMOTION SETUP
# =========================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

music_dist = {
    0: "songs/angry.csv",
    1: "songs/disgusted.csv",
    2: "songs/fearful.csv",
    3: "songs/happy.csv",
    4: "songs/neutral.csv",
    5: "songs/sad.csv",
    6: "songs/surprised.csv"
}

# =========================
# LOAD MODEL
# =========================
emotion_model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(48, 48, 1)),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Dropout(0.25),
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Dropout(0.25),
    Flatten(),
    Dense(1024, activation='relu'),
    Dropout(0.5),
    Dense(7, activation='softmax')
])

emotion_model.load_weights("model.h5")
cv2.ocl.setUseOpenCL(False)

# =========================
# MUSIC RECOMMENDATION
# =========================
def music_rec():
    df = pd.read_csv(music_dist[show_text[0]])
    return df[['Category', 'Name', 'Album', 'Artist']].head(15)

df1 = music_rec()

# =========================
# CAMERA
# =========================
cap = cv2.VideoCapture(0)

def predict_emotion_async(roi):
    global show_text, df1
    prediction = emotion_model.predict(roi, verbose=0)
    show_text[0] = int(np.argmax(prediction))
    df1 = music_rec()

class VideoCamera:
    def get_frame(self):
        global capture_now, freeze_frame, last_frame, df1, frame_count

        ret, frame = cap.read()
        if not ret:
            frame = last_frame if last_frame is not None else np.zeros((360, 480, 3), dtype=np.uint8)

        frame = cv2.resize(frame, (480, 360))

        if not freeze_frame:
            last_frame = frame.copy()

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Reduce face detection frequency
        frame_count += 1
        faces = []
        if frame_count % 5 == 0:
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # 📸 Capture emotion
        if capture_now and len(faces) > 0:
            x, y, w, h = faces[0]
            roi = gray[y:y+h, x:x+w]
            roi = cv2.resize(roi, (48, 48))
            roi = roi / 255.0
            roi = roi.reshape(1, 48, 48, 1)

            threading.Thread(
                target=predict_emotion_async,
                args=(roi,),
                daemon=True
            ).start()

            freeze_frame = True
            capture_now = False

        _, jpeg = cv2.imencode('.jpg', frame)
        return jpeg.tobytes(), df1

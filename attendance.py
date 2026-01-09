import cv2
import numpy as np
import pandas as pd
from datetime import datetime
import os

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer.yml")
labels = np.load("labels.npy", allow_pickle=True).item()

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

if not os.path.exists("attendance.xlsx"):
    pd.DataFrame(columns=["Student_ID", "Time"]).to_excel("attendance.xlsx", index=False)

marked = set()
cam = cv2.VideoCapture(0)

while True:
    ret, frame = cam.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        id_, conf = recognizer.predict(gray[y:y+h, x:x+w])
        name = labels[id_] if conf < 80 else "Unknown"

        if name != "Unknown" and name not in marked:
            marked.add(name)
            time = datetime.now().strftime("%H:%M:%S")
            df = pd.read_excel("attendance.xlsx")
            df.loc[len(df)] = [name, time]
            df.to_excel("attendance.xlsx", index=False)

        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
        cv2.putText(frame, name, (x,y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,0,0), 2)

    cv2.imshow("Attendance System", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cam.release()
cv2.destroyAllWindows()

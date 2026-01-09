import tkinter as tk
import cv2
import numpy as np
import pandas as pd
from datetime import datetime
import os

def start_attendance():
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
            face_img = gray[y:y+h, x:x+w]
            face_img = cv2.resize(face_img, (200, 200))

            id_, conf = recognizer.predict(face_img)
            name = labels[id_] if conf < 65 else "Unknown"

            if name != "Unknown" and name not in marked:
                marked.add(name)
                time = datetime.now().strftime("%H:%M:%S")
                df = pd.read_excel("attendance.xlsx")
                df.loc[len(df)] = [name, time]
                df.to_excel("attendance.xlsx", index=False)

            cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
            cv2.putText(frame, name, (x,y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,0,0), 2)

        cv2.imshow("Attendance Camera", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cam.release()
    cv2.destroyAllWindows()

def exit_app():
    window.destroy()

window = tk.Tk()
window.title("Smart Face Attendance System")
window.geometry("400x300")
window.configure(bg="#f0f0f0")

title = tk.Label(window, text="Face Recognition Attendance",
                 font=("Arial", 16, "bold"), bg="#f0f0f0")
title.pack(pady=30)

start_btn = tk.Button(window, text="Start Attendance",
                      font=("Arial", 12),
                      bg="green", fg="white",
                      width=20, command=start_attendance)
start_btn.pack(pady=15)

exit_btn = tk.Button(window, text="Exit",
                     font=("Arial", 12),
                     bg="red", fg="white",
                     width=20, command=exit_app)
exit_btn.pack(pady=10)

window.mainloop()

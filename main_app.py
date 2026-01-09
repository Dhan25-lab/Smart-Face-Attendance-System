import tkinter as tk
from tkinter import messagebox
import cv2
import numpy as np
import pandas as pd
from datetime import datetime
import os

# ---------------- CONFIG ----------------
TEACHER_USERNAME = "admin"
TEACHER_PASSWORD = "admin123"
BG_COLOR = "#f4f6f8"
CARD_COLOR = "#ffffff"
PRIMARY = "#2563eb"
SUCCESS = "#16a34a"
DANGER = "#dc2626"
TEXT = "#1f2937"

# ---------------- ATTENDANCE ----------------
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

            cv2.rectangle(frame, (x, y), (x+w, y+h), (22, 163, 74), 2)
            cv2.putText(frame, name, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (37, 99, 235), 2)

        cv2.imshow("Smart Attendance Camera  (ESC to Exit)", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cam.release()
    cv2.destroyAllWindows()

# ---------------- DASHBOARD ----------------
def open_dashboard():
    dash = tk.Tk()
    dash.title("Teacher Dashboard")
    dash.geometry("520x380")
    dash.configure(bg=BG_COLOR)

    card = tk.Frame(dash, bg=CARD_COLOR, bd=0)
    card.place(relx=0.5, rely=0.5, anchor="center", width=420, height=400)


    tk.Label(card, text="Teacher Dashboard",
             font=("Segoe UI", 18, "bold"),
             bg=CARD_COLOR, fg=TEXT).pack(pady=30)

    tk.Button(card, text="▶  Start Attendance",
              font=("Segoe UI", 12, "bold"),
              bg=SUCCESS, fg="white",
              activebackground="#15803d",
              width=25, height=2,
              bd=0, command=start_attendance).pack(pady=15)

    tk.Button(card, text="✖  Exit",
              font=("Segoe UI", 11),
              bg=DANGER, fg="white",
              activebackground="#b91c1c",
              width=25, height=2,
              bd=0, command=dash.destroy).pack(pady=10)

    dash.mainloop()

# ---------------- LOGIN ----------------
def login():
    if user_entry.get() == TEACHER_USERNAME and pass_entry.get() == TEACHER_PASSWORD:
        messagebox.showinfo("Login Successful", "Welcome Teacher")
        login_win.destroy()
        open_dashboard()
    else:
        messagebox.showerror("Login Failed", "Invalid Credentials")

# ---------------- LOGIN WINDOW ----------------
login_win = tk.Tk()
login_win.title("Smart Attendance System")
login_win.geometry("520x480")
login_win.configure(bg=BG_COLOR)

card = tk.Frame(login_win, bg=CARD_COLOR, bd=0)
card.place(relx=0.5, rely=0.5, anchor="center", width=420, height=320)

tk.Label(card, text="Smart Attendance System",
         font=("Segoe UI", 20, "bold"),
         bg=CARD_COLOR, fg=TEXT).pack(pady=15)

tk.Label(card, text="Teacher Login",
         font=("Segoe UI", 13),
         bg=CARD_COLOR, fg="#4b5563").pack(pady=5)

tk.Label(card, text="Username",
         bg=CARD_COLOR, fg=TEXT).pack(pady=(20, 5))
user_entry = tk.Entry(card, font=("Segoe UI", 11), width=30)
user_entry.pack()

tk.Label(card, text="Password",
         bg=CARD_COLOR, fg=TEXT).pack(pady=(15, 5))
pass_entry = tk.Entry(card, font=("Segoe UI", 11), width=30, show="*")
pass_entry.pack()

tk.Button(card, text="Login",
          font=("Segoe UI", 12, "bold"),
          bg=PRIMARY, fg="white",
          activebackground="#1d4ed8",
          width=20, height=2,
          bd=0, command=login).pack(pady=20)

login_win.mainloop()

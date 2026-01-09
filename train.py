import cv2
import os
import numpy as np

recognizer = cv2.face.LBPHFaceRecognizer_create()
faces = []
labels = []
label_map = {}
label_id = 0

for person in os.listdir("dataset"):
    label_map[label_id] = person
    for img in os.listdir(f"dataset/{person}"):
        image = cv2.imread(f"dataset/{person}/{img}", cv2.IMREAD_GRAYSCALE)
        faces.append(image)
        labels.append(label_id)
    label_id += 1

recognizer.train(faces, np.array(labels))
recognizer.save("trainer.yml")

np.save("labels.npy", label_map)
print("Training completed")

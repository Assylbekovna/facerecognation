import os
import cv2
from detect_face import detect_face

DATASET_DIR = "dataset/dataset"
OUTPUT_DIR = "processed"

os.makedirs(OUTPUT_DIR, exist_ok=True)

for person in os.listdir(DATASET_DIR):
    person_path = os.path.join(DATASET_DIR, person)
    output_person_path = os.path.join(OUTPUT_DIR, person)

    if not os.path.isdir(person_path):
        continue

    os.makedirs(output_person_path, exist_ok=True)

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)
        img = cv2.imread(img_path)

        if img is None:
            continue

        face = detect_face(img)
        if face is None:
            continue

        face = cv2.resize(face, (128, 128))
        face = cv2.equalizeHist(face)

        save_path = os.path.join(output_person_path, img_name)
        cv2.imwrite(save_path, face)

print("✅ Preprocessing аяқталды")

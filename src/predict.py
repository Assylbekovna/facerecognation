import os
import cv2
import pickle
import numpy as np
from skimage.feature import hog
from detect_face import cascade

THRESHOLD = 60  # %

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "dataset", "dataset")

# модель
with open(os.path.join(BASE_DIR, "models/face_model.pkl"), "rb") as f:
    model = pickle.load(f)

for person in os.listdir(DATASET_DIR):
    person_dir = os.path.join(DATASET_DIR, person)
    if not os.path.isdir(person_dir):
        continue

    for img_name in os.listdir(person_dir):
        img_path = os.path.join(person_dir, img_name)
        print(f"\n📸 Фото: {person}/{img_name}")

        img = cv2.imread(img_path)
        if img is None:
            print("❌ Сурет оқылмады")
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, 1.3, 5)

        if len(faces) == 0:
            print("❌ Лицо не найдено")
            continue

        x, y, w, h = faces[0]
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (128, 128))
        face = cv2.equalizeHist(face)

        features = hog(
            face,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys"
        ).reshape(1, -1)

        probs = model.predict_proba(features)[0]
        classes = model.classes_

        results = sorted(
            zip(classes, probs),
            key=lambda x: x[1],
            reverse=True
        )

        print("🔍 Тану нәтижесі:")
        for i, (name, p) in enumerate(results[:3], start=1):
            print(f"{i}️⃣ {name} — {p*100:.1f}%")

        best_name, best_prob = results[0]
        if best_prob * 100 >= THRESHOLD:
            print(f"✅ ДОСТУП РАЗРЕШЁН: {best_name}")
        else:
            print("❌ ДОСТУП ЗАПРЕЩЁН")

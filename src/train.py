import pickle
from sklearn.svm import SVC
from features import load_features

X, y = load_features()

model = SVC(kernel="linear", probability=True)
model.fit(X, y)

with open("models/face_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Модель оқытылды және сақталды")

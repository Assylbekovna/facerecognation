import cv2

cascade = cv2.CascadeClassifier(
    "src/cascades/haarcascade_frontalface_default.xml"
)

def detect_face(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    if faces is None or len(faces) == 0:
        return None

    x, y, w, h = faces[0]
    return gray[y:y+h, x:x+w]

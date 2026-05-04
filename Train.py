import cv2, os
import numpy as np
from PIL import Image

def getImagesAndLabels(path):
    imagePaths = [os.path.join(path, f) for f in os.listdir(path)]

    faces = []
    Ids = []

    for imagePath in imagePaths:
        pilImage = Image.open(imagePath).convert('L')
        imageNp = np.array(pilImage, 'uint8')

        Id = int(os.path.split(imagePath)[-1].split(".")[1])

        faces.append(imageNp)
        Ids.append(Id)

    return faces, Ids


def TrainImages():
    # ✅ pakai LBPH
    recognizer = cv2.face.LBPHFaceRecognizer_create()

    # ❌ hapus hh.xml → tidak dipakai di training
    # detector = cv2.CascadeClassifier(...)

    # ✅ ambil data
    faces, Ids = getImagesAndLabels("TrainingImage")

    if len(faces) == 0:
        print("❌ Tidak ada gambar di TrainingImage")
        return

    # ✅ training
    recognizer.train(faces, np.array(Ids))

    # ✅ pastikan folder ada
    if not os.path.exists("TrainData"):
        os.makedirs("TrainData")

    # ✅ save model
    recognizer.save("TrainData/Trainner.yml")

    print("✅ Training selesai, data disimpan di TrainData/Trainner.yml")


TrainImages()
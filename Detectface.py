import cv2, os, csv
import pandas as pd

# ✅ Rapikan CSV (hapus duplikat)
df = pd.read_csv('Profile.csv')
df.drop_duplicates(subset='Ids', keep='first', inplace=True)
df.to_csv('Profile.csv', index=False)

def DetectFace():
    print('Detecting Login Face')

    # ✅ Load semua ID & nama
    users = {}
    with open('Profile.csv') as f:
        reader = csv.DictReader(f)
        for row in reader:
            users[int(row['Ids'])] = row['Name']

    # ✅ Load model
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read("TrainData/Trainner.yml")

    # ✅ Haarcascade (FIX)
    faceCascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    # ✅ Folder unknown
    os.makedirs("UnknownFaces", exist_ok=True)

    cam = cv2.VideoCapture(0)
    font = cv2.FONT_HERSHEY_SIMPLEX

    while True:
        ret, frame = cam.read()
        if not ret:
            print("❌ Kamera error")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = faceCascade.detectMultiScale(gray, 1.3, 5)

        detected_name = None

        for (x, y, w, h) in faces:
            Id, confidence = recognizer.predict(gray[y:y+h, x:x+w])

            if confidence < 80 and Id in users:
                name = users[Id]
                detected_name = name
                label = name
            else:
                label = "Unknown"

                # simpan wajah tidak dikenal
                count = len(os.listdir("UnknownFaces")) + 1
                cv2.imwrite(f"UnknownFaces/Image{count}.jpg", frame[y:y+h, x:x+w])

            cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
            cv2.putText(frame, label, (x, y+h), font, 1, (255,255,255), 2)

        cv2.imshow("Face Login", frame)

        # ✅ LOGIN LOGIC YANG BENAR
        if detected_name:
            print(f"✅ Login berhasil: {detected_name}")
            break

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()

DetectFace()
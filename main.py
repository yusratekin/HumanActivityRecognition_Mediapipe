'''
Problem Tanimi: Pose estimation and action classification
Mediapipe: google'nin gercek zamanli yapay zaka temelli gorsel isleme kutuphanesi
'''

# Import Libraries
import cv2
import mediapipe as mp
import numpy as np


# Aci hesaplama yardimci fonksiyon
def calculate_angle(a, b, c):  # a = (x,y)
    """
    uc nokta arasindaki aciyi derece cinsinden hesaplar
    """
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180 / np.pi)

    if angle > 180.0:
        angle = 360 - angle

    return angle


# mediapipe modulleri tanimla
mp_drawing = mp.solutions.drawing_utils  # video yada goruntu uzerine cizim
mp_pose = mp.solutions.pose  # pose modulu

# video dosyasini yukle
cap = cv2.VideoCapture("squat_test1.avi")

# kural tabanli poz tahmini gerceklestir
counter = 0  # squat sayisini hesaplama
stage = None  # down yada up


def classify_pose(knee_angle):
    """
    diz acisina gore pose siniflandirma
    """
    if knee_angle < 100:
        return "Squatting"
    elif 100 <= knee_angle <= 160:
        return "Lunging"
    else:
        return "Standing"


# print(calculate_angle((0,1), (0,0), (1,0)))
# print(classify_pose(150))


# pose modulunu olustur, yaptiklarimizi birlestir
with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
    while cap.isOpened():  # video acik oldugu surece veya video oldugu surece
        ret, frame = cap.read()
        if not ret:  # video bittiyse while dongusunden cik
            break

        # goruntuyu rgb formatina cevirme (mediapipe icin)
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False

        # poz tahmini yap
        results = pose.process(image)

        # goruntuyu tekrar bgr'a cevir opencv icin
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        try:
            landmarks = results.pose_landmarks.landmark

            # sag kalca, diz, ayak bilekleri
            hip = [
                landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x,
                landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y
            ]  # (x, y)

            knee = [
                landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].x,
                landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].y
            ]

            ankle = [
                landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].x,
                landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].y
            ]

            # diz acisini hesapla
            angle = calculate_angle(hip, knee, ankle)

            # pose siniflandirma
            current_pose = classify_pose(angle)

            # squat sayaci ayarlama
            if angle < 90:
                stage = "down"
            if angle > 160 and stage == "down":
                stage = "up"
                counter += 1

            # ekrana bilgi yazdirma
            cv2.putText(image, f"Diz aci: {int(angle)}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(image, f"Squat sayisi: {counter}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
            cv2.putText(image, f"Pose: {current_pose}", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

        except Exception:
            # landmark yoksa/hatada atla
            pass

        # anahtar noktaları ve bağlantıları çiz
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                image,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2, circle_radius=2)
            )

        cv2.imshow("Pose classifier ile squat sayisi", image)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

# kaynakları serbest bırak
cap.release()
cv2.destroyAllWindows()

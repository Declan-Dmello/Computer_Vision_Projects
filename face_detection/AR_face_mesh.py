import cv2
import mediapipe as mp

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh()

cap = cv2.VideoCapture(0)


while cap.isOpened():
    success, image = cap.read()
    if not success:
        break

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(image_rgb)

    if results.multi_face_landmarks:
        for landmarks in results.multi_face_landmarks:
            for idx in [33, 263]:
                x = int(landmarks.landmark[idx].x * image.shape[1])
                y = int(landmarks.landmark[idx].y * image.shape[0])
                cv2.circle(image, (x, y), 5, (0, 255, 0), -1)


    cv2.imshow('Glasses AR Try-On', image)
    if cv2.waitKey(5) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()

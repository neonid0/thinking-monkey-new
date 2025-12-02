## STEP 3: Initialize MediaPipe Hands and Face Detection
import cv2 
import mediapipe as mp
import numpy as np

## ---- STEP 3 ----
mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_detection
mp_draw = mp.solutions.drawing_utils
## ---- STEP 3 ----

cap = cv2.VideoCapture(0)

# Load images
normal_img = cv2.imread("src/monkey-normal.jpg")
think_img = cv2.imread("src/monkey-thinking.jpg")
know_img = cv2.imread("src/monkey-knowing.jpg")
current_img = normal_img

cv2.namedWindow("Monkey State", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Monkey State", 400, 400)

cv2.namedWindow("Webcam Feed", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Webcam Feed", 640, 480)

while cap.isOpened():

    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    cv2.imshow("Webcam Feed", frame)

    cv2.imshow("Monkey State", current_img)

    cv2.waitKey(1) & 0xFF
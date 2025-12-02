## STEP 1
import cv2 
import mediapipe as mp
import numpy as np

cap = cv2.VideoCapture(0)

## STEP 3
mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_detection
mp_draw = mp.solutions.drawing_utils
## STEP 3

# Load images
normal_img = cv2.imread("src/monkey-normal.jpg")
think_img = cv2.imread("src/monkey-thinking.jpg")
know_img = cv2.imread("src/monkey-knowing.jpg")
current_img = normal_img

# STEP 2
cv2.namedWindow("Monkey State", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Monkey State", 400, 400)

cv2.namedWindow("Webcam Feed", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Webcam Feed", 640, 480)

while True:
    ret, frame = cap.read()

    cv2.imshow("Webcam Feed", frame)

    cv2.imshow("Monkey State", current_img)

    cv2.waitKey(1) & 0xFF


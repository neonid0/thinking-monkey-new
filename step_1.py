## STEP 1
import cv2 
import mediapipe as mp
import numpy as np

cap = cv2.VideoCapture(0)

# Load images
normal_img = cv2.imread("src/monkey-normal.jpg")
think_img = cv2.imread("src/monkey-thinking.jpg")
know_img = cv2.imread("src/monkey-knowing.jpg")
current_img = normal_img


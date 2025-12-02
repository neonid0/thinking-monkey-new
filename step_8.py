## STEP 8: Final integration of all components
import cv2 
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_detection
mp_draw = mp.solutions.drawing_utils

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

def get_finger_status(hand_landmarks):
    
    tip_ids = [4, 8, 12, 16, 20]
    fingers = []
    lm = hand_landmarks.landmark

    # Thumb (compare x coordinate)
    fingers.append(1 if lm[tip_ids[0]].x < lm[tip_ids[0] - 1].x else 0)

    # Other fingers (compare y coordinates)
    for i in range(1, 5):
        fingers.append(1 if lm[tip_ids[i]].y < lm[tip_ids[i] - 2].y else 0)

    return fingers

# STEP8: Helper function to get index finger tip position
def get_index_tip(hand_landmarks, frame_shape):

    h, w, _ = frame_shape
    lm = hand_landmarks.landmark[8]
    return int(lm.x * w), int(lm.y * h)



with (
    mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.3) as hands,
    mp_face.FaceDetection(min_detection_confidence=0.5) as face_detector,
):
    while cap.isOpened():

        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        hand_result = hands.process(rgb)
        face_result = face_detector.process(rgb)

        if hand_result.multi_hand_landmarks:
            for hand_landmarks in hand_result.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                fingers = get_finger_status(hand_landmarks)
                index_x, index_y = get_index_tip(hand_landmarks, frame.shape)

                only_index_up = fingers == [0, 1, 0, 0, 0]
                only_middle_up = fingers == [0, 0, 1, 0, 0]
                only_ring_up = fingers == [0, 0, 0, 1, 0]

                near_head = False
                if face_result.detections:
                    detection = face_result.detections[0]
                    box = detection.location_data.relative_bounding_box
                    h, w, _ = frame.shape
                    face_center_x = int((box.xmin + box.width / 2) * w)
                    face_center_y = int((box.ymin + box.height / 2) * h)
                    dist = np.hypot(index_x - face_center_x, index_y - face_center_y)
                    near_head = dist < 80  # adjust threshold
                    cv2.circle(
                        frame, (face_center_x, face_center_y), 8, (255, 0, 0), -1
                    )
                    cv2.putText(
                        frame,
                        f"Dist:{int(dist)}",
                        (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 0),
                        2,
                    )


                # STEP6: Trigger thinking monkey
                if only_index_up or only_middle_up or only_ring_up:
                    current_img = know_img
                elif near_head:
                    current_img = think_img
                else:
                    current_img = normal_img


        cv2.imshow("Webcam Feed", frame)

        cv2.imshow("Monkey State", current_img)

        if cv2.waitKey(1) & 0xFF == 27:  # Press 'Esc' to exit
            break

# Cleanup
cap.release()
cv2.destroyAllWindows()
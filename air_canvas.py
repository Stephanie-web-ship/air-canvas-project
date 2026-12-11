import cv2
import numpy as np
import mediapipe as mp

# ---------------- Camera ----------------
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# ---------------- MediaPipe Hands ----------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

# ---------------- Canvas ----------------
canvas = np.zeros((720, 1280, 3), dtype=np.uint8)

prev_x, prev_y = None, None
smooth_x, smooth_y = None, None
alpha = 0.2  # smoothing factor

# ---------------- Colors ----------------
colors = {
    "RED": (0, 0, 255),    
    "GREEN": (0, 255, 0),
    "BLUE": (255, 0, 0),
    "YELLOW": (0, 255, 255),
    "ERASER": (0, 0, 0)
}
color_keys = list(colors.keys())
current_color = colors["RED"]

# ---------------- Window Setup ----------------
cv2.namedWindow("Air Canvas", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Air Canvas", 1280, 720)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # ---------------- Draw Color Bar ----------------
    bar_height = 60
    box_width = w // len(colors)

    for i, (name, color) in enumerate(colors.items()):
        x1 = i * box_width
        x2 = (i + 1) * box_width
        cv2.rectangle(frame, (x1, 0), (x2, bar_height), color, -1)
        cv2.putText(
            frame, name, (x1 + 10, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8,
            (255, 255, 255), 2
        )

    # ---------------- Hand Detection ----------------
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        hand = result.multi_hand_landmarks[0]
        landmarks = hand.landmark

        index_tip = landmarks[8]
        middle_tip = landmarks[12]

        index_up = index_tip.y < landmarks[6].y
        middle_up = middle_tip.y < landmarks[10].y

        x = int(index_tip.x * w)
        y = int(index_tip.y * h)

        # ---------------- Color Selection ----------------
        if y < bar_height:
            index = x // box_width
            if index < len(color_keys):
                current_color = colors[color_keys[index]]
            prev_x, prev_y = None, None
            smooth_x, smooth_y = None, None

        # ---------------- Drawing (ONLY index finger) ----------------
        elif index_up and not middle_up:
            if smooth_x is None:
                smooth_x, smooth_y = x, y
            else:
                smooth_x = int(alpha * x + (1 - alpha) * smooth_x)
                smooth_y = int(alpha * y + (1 - alpha) * smooth_y)

            if prev_x is not None:
                thickness = 30 if current_color == (0, 0, 0) else 8
                cv2.line(
                    canvas,
                    (prev_x, prev_y),
                    (smooth_x, smooth_y),
                    current_color,
                    thickness
                )

            prev_x, prev_y = smooth_x, smooth_y

        # ---------------- Stop Drawing ----------------
        else:
            prev_x, prev_y = None, None
            smooth_x, smooth_y = None, None

        mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

    else:
        prev_x, prev_y = None, None
        smooth_x, smooth_y = None, None

    # ---------------- Overlay Canvas ----------------
    mask = canvas > 0
    frame[mask] = canvas[mask]

    cv2.imshow("Air Canvas", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):
        canvas[:] = 0  # Clear screen

cap.release()
cv2.destroyAllWindows()



import atexit
import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time
from controller import config
from controller.cursor_smoothing import CursorSmoother
from controller.gesture_engine import ClickEdgeDetector, LandmarkError, control_point, is_fist as geometry_is_fist, validate_landmarks

# --- OPTIMIZED SETTINGS FOR i5 LAPTOP ---
W_CAM, H_CAM = 640, 480
FRAME_R = config.PUBLIC_CONTROL_MARGIN

pyautogui.FAILSAFE = False 
pyautogui.PAUSE = config.PYAUTOGUI_PAUSE_S
SCR_W, SCR_H = pyautogui.size()

# Variables
cursor_smoother = CursorSmoother(
    smoothing=config.PUBLIC_CURSOR_SMOOTHING,
    jitter_threshold=config.PUBLIC_CURSOR_JITTER_THRESHOLD,
    sample_window=config.PUBLIC_CURSOR_MEDIAN_WINDOW,
)
click_edges = ClickEdgeDetector()
pTime = 0
debug_overlay = False

# Quit Variables
fist_detected_time = 0
holding_fist = False
QUIT_HOLD_DURATION = 2   # Hold fist 2 seconds to exit

# --- Initialization ---
cap = cv2.VideoCapture(0)
cap.set(3, W_CAM)
cap.set(4, H_CAM)

mpHands = mp.solutions.hands
hands = mpHands.Hands(max_num_hands=1,
                      min_detection_confidence=0.7,
                      min_tracking_confidence=0.7)
mpDraw = mp.solutions.drawing_utils


def cleanup():
    """Release camera, tracker, and preview resources on every exit path."""
    atexit.unregister(cleanup)
    try:
        cap.release()
    finally:
        try:
            hands.close()
        finally:
            cv2.destroyAllWindows()


def run_mouse_action(action, *args, **kwargs):
    """Surface mouse failures and clean up before the Public run terminates."""
    try:
        return action(*args, **kwargs)
    except Exception:
        cleanup()
        raise


atexit.register(cleanup)

# IDs
INDEX_FINGER_TIP = 8
MIDDLE_FINGER_TIP = 12
RING_FINGER_TIP = 16
PINKY_FINGER_TIP = 20
THUMB_TIP = 4


# ---------------------
# SUPER STABLE FIST DETECTION FUNCTION
# ---------------------
def is_fist(lmList):
    """Use the shared orientation-tolerant, validated fist classifier."""
    return geometry_is_fist(lmList)


# --------------- MAIN LOOP ---------------
while True:
    success, img = cap.read()
    if not success:
        continue

    img = cv2.flip(img, 1)
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    lmList = []
    cursor_diagnostics = None
    click_diagnostics = None
    if results.multi_hand_landmarks:
        # MAX_NUM_HANDS is one; keep this hand's landmarks in their own list.
        handLms = results.multi_hand_landmarks[0]
        mpDraw.draw_landmarks(img, handLms, mpHands.HAND_CONNECTIONS)
        h, w, _ = img.shape
        for id, lm in enumerate(handLms.landmark):
            x, y = int(lm.x * w), int(lm.y * h)
            lmList.append([id, x, y])

    try:
        points = validate_landmarks(lmList) if lmList else None
    except LandmarkError:
        points = None

    if points is None:
        click_edges.reset()
        holding_fist = False

    if points is not None:
        x_index, y_index = points[8]
        x_middle, y_middle = points[12]
        x_thumb, y_thumb = points[4]

        # Follow the index fingertip for cursor movement.
        control_x, control_y = control_point(lmList)

        # Draw Control Box
        cv2.rectangle(img, (FRAME_R, FRAME_R), (W_CAM - FRAME_R, H_CAM - FRAME_R),
                      (255, 0, 255), 2)


        # -----------------------------
        # 1. FIST DETECTION (EXIT)
        # -----------------------------
        if is_fist(lmList):
            if not holding_fist:
                fist_detected_time = time.time()
                holding_fist = True

            elapsed = time.time() - fist_detected_time
            countdown = QUIT_HOLD_DURATION - elapsed

            if countdown <= 0:
                break
            else:
                cv2.putText(img, f"Hold Fist to Quit: {countdown:.1f}s",
                            (50, 420), cv2.FONT_HERSHEY_SIMPLEX, 1,
                            (0, 0, 255), 3)

        else:
            holding_fist = False

            # -----------------------------
            # 2. MOVEMENT LOGIC
            # -----------------------------
            # Use the last valid pixel coordinate so the Windows taskbar edge
            # is reachable without asking PyAutoGUI to move off-screen.
            x_map = np.interp(control_x, (FRAME_R, W_CAM - FRAME_R), (0, SCR_W - 1))
            y_map = np.interp(control_y, (FRAME_R, H_CAM - FRAME_R), (0, SCR_H - 1))

            emitted_position = cursor_smoother.update(x_map, y_map)
            cursor_diagnostics = (
                x_map,
                y_map,
                cursor_smoother.filtered_target,
                cursor_smoother.movement_distance,
                emitted_position,
            )
            if emitted_position is not None:
                run_mouse_action(pyautogui.moveTo, *emitted_position)

            cv2.circle(img, (control_x, control_y), 10, (255, 0, 255), cv2.FILLED)


            # -----------------------------
            # 3. CLICK DETECTION
            # -----------------------------
            dist_index_thumb = np.hypot(x_index - x_thumb, y_index - y_thumb)
            dist_middle_thumb = np.hypot(x_middle - x_thumb, y_middle - y_thumb)
            palm_width = np.hypot(
                points[5][0] - points[17][0], points[5][1] - points[17][1]
            )
            left_click, right_click = click_edges.update(
                dist_index_thumb, dist_middle_thumb, palm_width=palm_width
            )
            click_diagnostics = (
                dist_index_thumb,
                dist_middle_thumb,
                palm_width,
                click_edges._active["left"],
                click_edges._active["right"],
            )

            if dist_index_thumb < palm_width * config.CLICK_PINCH_ACTIVATION_PALM_RATIO:
                cv2.circle(img, (x_index, y_index), 15, (0, 255, 0), cv2.FILLED)
            if dist_middle_thumb < palm_width * config.CLICK_PINCH_ACTIVATION_PALM_RATIO:
                cv2.circle(img, (x_middle, y_middle), 15, (0, 0, 255), cv2.FILLED)
            if left_click:
                run_mouse_action(pyautogui.click, button="left")
            elif right_click:
                run_mouse_action(pyautogui.click, button="right")

    # FPS
    cTime = time.time()
    fps = 1 / (cTime - pTime) if cTime != pTime else 0
    pTime = cTime

    cv2.putText(img, f"FPS: {int(fps)}", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    if debug_overlay and cursor_diagnostics is not None:
        raw_x, raw_y, filtered, movement_distance, emitted = cursor_diagnostics
        cv2.putText(
            img,
            "Cursor target ({:.1f}, {:.1f}) filtered {} delta {:.1f}px output {}".format(
                raw_x,
                raw_y,
                tuple(round(value, 1) for value in filtered),
                movement_distance,
                emitted,
            ),
            (20, 82),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 0),
            1,
        )
    if debug_overlay and click_diagnostics is not None:
        left_distance, right_distance, palm_width, left_active, right_active = click_diagnostics
        cv2.putText(
            img,
            "Pinch L {:.1f}px R {:.1f}px palm {:.1f}px | active L:{} R:{}".format(
                left_distance,
                right_distance,
                palm_width,
                left_active,
                right_active,
            ),
            (20, 108),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 0),
            1,
        )

    cv2.imshow("Virtual Mouse Control", img)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    if key == ord('d'):
        debug_overlay = not debug_overlay

cleanup()

# requirements:
# pip install opencv-python mediapipe

import cv2
import os
import time
from collections import deque
import mediapipe as mp

# ---------- CONFIG ----------
LABEL_LAST2 = "13"                # last two digits of roll number
GESTURES = ["stop", "thumbs_up", "peace"]
TARGET_SIZE = (192, 168)          # (width, height)
OUTPUT_ROOT = "dataset"           # base folder
AUTO_CAPTURE = True               # start with auto capture on
STABILITY_FRAMES = 6              # how many consecutive frames must match gesture
COOLDOWN_SEC = 0.35               # min time between auto captures for same gesture
MAX_PER_GESTURE = 100             # stop after reaching this per gesture (set higher/lower as needed)

# ---------- SETUP ----------
for g in GESTURES:
    os.makedirs(os.path.join(OUTPUT_ROOT, g), exist_ok=True)

def next_index_for(gesture):
    folder = os.path.join(OUTPUT_ROOT, gesture)
    nums = []
    for name in os.listdir(folder):
        if name.endswith(".jpg") and name.startswith(f"{LABEL_LAST2}_{gesture}_"):
            try:
                nums.append(int(name.split("_")[-1].split(".")[0]))
            except:
                pass
    return (max(nums) + 1) if nums else 1

# ---------- MediaPipe Hands ----------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Finger indices in MediaPipe
# Thumb: 4 (tip), Index: 8, Middle: 12, Ring: 16, Pinky: 20
TIP_IDS = [4, 8, 12, 16, 20]

def finger_states(hand_landmarks):
    """Return a dict of which fingers are extended: thumb, index, middle, ring, pinky (True/False)."""
    lm = hand_landmarks.landmark

    # Heuristic:
    # For index, middle, ring, pinky: tip y < pip y => extended (assuming image origin at top-left)
    # For thumb: compare x positions (right hand vs left hand); use tip and IP/CMC
    states = {}

    # Decide handness horizontally: compare wrist to index MCP
    wrist_x = lm[0].x
    index_mcp_x = lm[5].x
    is_right_hand = index_mcp_x < wrist_x  # rough guess (camera mirrored later)

    # Thumb
    thumb_tip_x = lm[4].x
    thumb_ip_x  = lm[3].x
    if is_right_hand:
        states["thumb"] = thumb_tip_x < thumb_ip_x   # tip further left than IP -> extended
    else:
        states["thumb"] = thumb_tip_x > thumb_ip_x   # tip further right than IP -> extended

    # Other fingers
    states["index"]  = lm[8].y  < lm[6].y
    states["middle"] = lm[12].y < lm[10].y
    states["ring"]   = lm[16].y < lm[14].y
    states["pinky"]  = lm[20].y < lm[18].y
    return states

def classify_gesture(hand_landmarks):
    s = finger_states(hand_landmarks)

    # STOP: all five extended
    if all(s.values()):
        return "stop"

    # THUMBS UP: thumb extended, others folded
    if s["thumb"] and not (s["index"] or s["middle"] or s["ring"] or s["pinky"]):
        # also check rough vertical orientation: thumb tip above wrist (y smaller)
        if hand_landmarks.landmark[4].y < hand_landmarks.landmark[0].y:
            return "thumbs_up"

    # PEACE: index & middle extended; ring & pinky folded; thumb can be either
    if s["index"] and s["middle"] and not s["ring"] and not s["pinky"]:
        return "peace"

    return None

def save_image(img_bgr, gesture, label_last2=LABEL_LAST2):
    # center-crop to maintain aspect before resize
    h, w = img_bgr.shape[:2]
    target_w, target_h = TARGET_SIZE
    target_ratio = target_w / target_h
    cur_ratio = w / h
    if cur_ratio > target_ratio:
        # too wide: crop width
        new_w = int(h * target_ratio)
        x0 = (w - new_w) // 2
        crop = img_bgr[:, x0:x0+new_w]
    else:
        # too tall: crop height
        new_h = int(w / target_ratio)
        y0 = (h - new_h) // 2
        crop = img_bgr[y0:y0+new_h, :]

    resized = cv2.resize(crop, TARGET_SIZE, interpolation=cv2.INTER_AREA)

    idx = next_index_for(gesture)
    filename = f"{label_last2}_{gesture}_{idx:04d}.jpg"
    path = os.path.join(OUTPUT_ROOT, gesture, filename)
    cv2.imwrite(path, resized)
    return path

def count_existing():
    counts = {}
    for g in GESTURES:
        counts[g] = len([f for f in os.listdir(os.path.join(OUTPUT_ROOT, g)) if f.endswith(".jpg")])
    return counts

def all_done():
    c = count_existing()
    return all(c[g] >= MAX_PER_GESTURE for g in GESTURES)

# ---------- MAIN LOOP ----------
cap = cv2.VideoCapture(0)  # change index if needed
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

detector = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

gesture_buffer = deque(maxlen=STABILITY_FRAMES)
last_saved_time = 0
manual_gesture = "stop"  # default manual selection

print("Controls: a=toggle auto, c=capture, 1/2/3=set manual gesture, q=quit")
print(f"Saving to: {os.path.abspath(OUTPUT_ROOT)}")
print(f"Auto-capture: {AUTO_CAPTURE}")

try:
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Failed to read from camera.")
            break

        # Flip for mirror view (easier to pose)
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = detector.process(rgb)

        detected_gesture = None
        if results.multi_hand_landmarks:
            for handLms in results.multi_hand_landmarks:
                detected_gesture = classify_gesture(handLms)
                mp_drawing.draw_landmarks(
                    frame, handLms, mp_hands.HAND_CONNECTIONS
                )
                break  # only first hand

        # Maintain stability buffer for auto
        gesture_buffer.append(detected_gesture)
        stable = (len(gesture_buffer) == STABILITY_FRAMES and
                  all(g == gesture_buffer[0] for g in gesture_buffer))

        # Overlay HUD
        counts = count_existing()
        status = f"AUTO:{'ON' if AUTO_CAPTURE else 'OFF'}  MANUAL:{manual_gesture}  "
        status += " | ".join([f"{g}:{counts[g]}/{MAX_PER_GESTURE}" for g in GESTURES])
        cv2.putText(frame, status, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        if detected_gesture:
            cv2.putText(frame, f"Detected: {detected_gesture}", (12, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
        else:
            cv2.putText(frame, "Detected: None", (12, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)

        # Auto-capture if stable & cooldown & not done for that gesture
        now = time.time()
        if AUTO_CAPTURE and stable and detected_gesture in GESTURES:
            # avoid over-capturing beyond MAX_PER_GESTURE
            if counts[detected_gesture] < MAX_PER_GESTURE and (now - last_saved_time) > COOLDOWN_SEC:
                saved = save_image(frame, detected_gesture)
                last_saved_time = now
                cv2.putText(frame, f"Saved: {os.path.basename(saved)}", (12, 92),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        cv2.imshow("Dataset Capture (press q to quit)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('a'):
            AUTO_CAPTURE = not AUTO_CAPTURE
        elif key == ord('1'):
            manual_gesture = "stop"
        elif key == ord('2'):
            manual_gesture = "thumbs_up"
        elif key == ord('3'):
            manual_gesture = "peace"
        elif key == ord('c'):
            # manual capture uses currently detected gesture if present, else the manual selection
            use_gesture = detected_gesture if detected_gesture in GESTURES else manual_gesture
            if count_existing()[use_gesture] >= MAX_PER_GESTURE:
                print(f"[Info] '{use_gesture}' already reached {MAX_PER_GESTURE}.")
            else:
                saved = save_image(frame, use_gesture)
                print("Saved:", saved)

        # Stop once all three gesture quotas reached
        if all_done():
            print("All gestures reached MAX_PER_GESTURE. Exiting.")
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
    detector.close()

# Face_recognization
import cv2
import os
import uuid
import time
import csv
from deepface import DeepFace

# === CONFIG ===
faces_db = r"C:\Users\AADYA\Desktop\faces"   # your known faces folder
attendance_csv = r"C:\Users\AADYA\Desktop\Attendance.csv"
cooldown_seconds = 2.0
position_match_thresh = 60
max_cache_age = 10.0
notification_duration = 2.0  # seconds

if not os.path.exists(attendance_csv):
    with open(attendance_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Name", "Time"])

marked = set()
try:
    with open(attendance_csv, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if "Name" in row and row["Name"]:
                marked.add(row["Name"])
except Exception:
    pass

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Camera not detected!")
    exit()

recent = []

def find_recent_entry(center):
    cx, cy = center
    for entry in recent:
        ex, ey = entry["center"]
        dist = ((cx-ex)**2 + (cy-ey)**2)**0.5
        if dist <= position_match_thresh:
            return entry
    return None

def cleanup_recent():
    now = time.time()
    recent[:] = [e for e in recent if now - e["last_seen"] <= max_cache_age]

def put_bottom_text(frame, text, color):
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.0
    thickness = 3
    (w, h), _ = cv2.getTextSize(text, font, font_scale, thickness)
    # Bottom center/right
    frame_h, frame_w = frame.shape[:2]
    x = frame_w - w - 20 if color == (0,255,0) else int((frame_w - w)/2)
    y = frame_h - 20
    cv2.putText(frame, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)

notification = {"text": "", "color": (0, 255, 0), "until": 0, "shown_for_name": ""}

print("🚀 Camera opened. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    now = time.time()
    for (x, y, w, h) in faces:
        cx = x + w//2
        cy = y + h//2
        entry = find_recent_entry((cx, cy))
        if entry:
            entry["last_seen"] = now

    cleanup_recent()

    displayed_notification = False
    current_name = None

    for (x, y, w, h) in faces:
        cx = x + w//2
        cy = y + h//2
        name = "Unknown"

        entry = find_recent_entry((cx, cy))
        do_search = False

        if entry is None:
            entry = {"center": (cx, cy), "name": None, "last_processed": 0.0, "last_seen": now}
            recent.append(entry)
            do_search = True
        else:
            if now - entry["last_processed"] >= cooldown_seconds:
                do_search = True

        if do_search:
            face_img = frame[y:y+h, x:x+w]
            temp_filename = f"temp_{uuid.uuid4().hex}.jpg"
            cv2.imwrite(temp_filename, face_img)

            try:
                result = DeepFace.find(img_path=temp_filename, db_path=faces_db,
                                       model_name="VGG-Face", enforce_detection=False, silent=True)

                if isinstance(result, list) and len(result) > 0 and not result[0].empty:
                    best_path = result[0].iloc[0]["identity"]
                    best_path = str(best_path)
                    name = os.path.splitext(os.path.basename(best_path))[0]
                    entry["name"] = name
                else:
                    entry["name"] = "Unknown"

            except Exception:
                entry["name"] = "Unknown"

            entry["last_processed"] = now
            entry["last_seen"] = now

            if os.path.exists(temp_filename):
                try:
                    os.remove(temp_filename)
                except Exception:
                    pass

        else:
            if entry.get("name"):
                name = entry["name"]
            else:
                name = "Unknown"

        # Notification & attendance logic
        if name != "Unknown":
            current_name = name
            if name not in marked:
                ts = time.strftime("%Y-%m-%d %H:%M:%S")
                try:
                    with open(attendance_csv, "a", newline="") as f:
                        writer = csv.writer(f)
                        writer.writerow([name, ts])
                    marked.add(name)
                    notification = {
                        "text": "Attendance marked",
                        "color": (0,255,0),
                        "until": time.time() + notification_duration,
                        "shown_for_name": name
                    }
                except Exception:
                    pass
            else:
                if notification.get("shown_for_name") != name or time.time() > notification["until"]:
                    notification = {
                        "text": "Attendance already marked",
                        "color": (0, 0, 255),
                        "until": time.time() + notification_duration,
                        "shown_for_name": name
                    }

        # Draw blue box and green name
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 3)
        cv2.putText(frame, name, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, (0, 255, 0), 3)

    # Draw notification if recent
    if notification["text"] and time.time() < notification["until"]:
        put_bottom_text(frame, notification["text"], notification["color"])

    cv2.imshow("Face Recognition (Prototype)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

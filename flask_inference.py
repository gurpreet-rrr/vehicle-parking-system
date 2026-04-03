



from flask import Flask, render_template, request, session, jsonify
import re
import json
import time
import csv
import os
from datetime import datetime
from flask_cors import CORS
import cv2
import numpy as np
from ultralytics import YOLO
import cvzone
from sort import *
from car_parking_coordinate_data import car_park_coordinate
import torch

app = Flask(__name__)
CORS(app)
app.secret_key = "a"

USER_DATA_FILE = "users.json"
JSON_FILE      = "contact_data.json"
LOG_FILE       = "parking_log.csv"


# ── User helpers ───────────────────────────────────────────────────────────────

def load_users():
    try:
        with open(USER_DATA_FILE, "r") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}

def save_users(users):
    with open(USER_DATA_FILE, "w") as f:
        json.dump(users, f, indent=4)


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route("/", methods=["GET", "POST"])
def project():
    return render_template("index.html")

@app.route("/hero")
def home():
    return render_template("index.html")

@app.route("/model")
def model_page():
    return render_template("model.html")

@app.route("/login")
def login():
    return render_template("login.html")

@app.route("/register")
def register():
    return render_template("register.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/submit_contact", methods=["POST"])
def submit_contact():
    name    = request.form.get("name")
    email   = request.form.get("email")
    message = request.form.get("message")
    contact_entry = {"name": name, "email": email, "message": message}
    try:
        with open(JSON_FILE, "r") as f:
            data = json.load(f)
    except FileNotFoundError:
        data = []
    data.append(contact_entry)
    with open(JSON_FILE, "w") as f:
        json.dump(data, f, indent=4)
    return jsonify({"status": "success", "message": "Contact details saved!"}), 200

@app.route("/reg", methods=["POST", "GET"])
def signup():
    msg = ""
    if request.method == "POST":
        name     = request.form["name"]
        email    = request.form["email"]
        password = request.form["password"]
        users    = load_users()
        if email in users:
            return render_template("login.html", error=True)
        elif not re.match(r"[^@]+@[^@]+\.[^@]+", email):
            msg = "Invalid email address"
        else:
            users[email] = {"name": name, "password": password}
            save_users(users)
            msg = "Account created successfully"
    return render_template("login.html", msg=msg)

@app.route("/log", methods=["POST", "GET"])
def login1():
    if request.method == "POST":
        email    = request.form["email"]
        password = request.form["password"]
        users    = load_users()
        user     = users.get(email)
        if user and user["password"] == password:
            session["Loggedin"] = True
            session["id"]       = email
            session["email"]    = email
            return render_template("model.html")
        else:
            return render_template("login.html", msg="Incorrect Email / Password")
    return render_template("login.html")


# ── Occupancy check ────────────────────────────────────────────────────────────

def is_parking_space_occupied(box_mid, parking_polygons):
    for idx, polygon in enumerate(parking_polygons):
        result = cv2.pointPolygonTest(polygon, box_mid, False)
        if result >= 0:
            return idx
    return None


# ── CSV log ────────────────────────────────────────────────────────────────────

def log_exit(car_id, slot_idx, entry_time, exit_time):
    duration     = exit_time - entry_time
    total_secs   = int(duration.total_seconds())
    h, rem       = divmod(total_secs, 3600)
    m, s         = divmod(rem, 60)
    duration_str = f"{h:02d}:{m:02d}:{s:02d}"
    file_exists  = os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Car ID", "Slot", "Entry Time", "Exit Time", "Duration"])
        writer.writerow([car_id, slot_idx + 1,
                         entry_time.strftime("%H:%M:%S"),
                         exit_time.strftime("%H:%M:%S"),
                         duration_str])


# ── Firebase push ──────────────────────────────────────────────────────────────

def push_to_firebase(total, occupied, available, active_cars, now):
    """Push occupancy + per-car timing data to Firebase Realtime DB."""
    try:
        # Build active cars data for Firebase
        cars_data = {}
        for car_id, info in active_cars.items():
            secs = int((now - info['entry_time']).total_seconds())
            h, rem = divmod(secs, 3600)
            m, s   = divmod(rem, 60)
            cars_data[f"car_{car_id}"] = {
                "car_id":     car_id,
                "slot":       info['slot'] + 1,
                "entry_time": info['entry_time'].strftime("%H:%M:%S"),
                "duration":   f"{h:02d}:{m:02d}:{s:02d}",
                "duration_seconds": secs
            }

        db.reference("parking").set({
            "total":     total,
            "occupied":  occupied,
            "available": available,
            "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
            "active_cars": cars_data
        })
    except Exception as e:
        print(f"[Firebase] Error: {e}")


# ── Side panel ─────────────────────────────────────────────────────────────────

def draw_side_panel(panel, active_cars, recent_exits):
    panel[:] = (20, 20, 20)
    h, w     = panel.shape[:2]
    now      = datetime.now()

    cv2.putText(panel, "PARKING MONITOR", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 229, 255), 2, cv2.LINE_AA)
    cv2.line(panel, (0, 40), (w, 40), (50, 50, 50), 1)

    cv2.putText(panel, f"ACTIVE ({len(active_cars)} cars)", (10, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 100), 1, cv2.LINE_AA)
    cv2.putText(panel, "ID   SLOT  ENTRY    DURATION", (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (100, 100, 100), 1, cv2.LINE_AA)
    cv2.line(panel, (0, 85), (w, 85), (40, 40, 40), 1)

    y = 102
    for car_id, info in list(active_cars.items())[:12]:
        slot_num = info['slot'] + 1
        secs     = int((now - info['entry_time']).total_seconds())
        dur_str  = f"{secs//3600:02d}:{(secs%3600)//60:02d}:{secs%60:02d}"
        color    = (0, 200, 255) if secs < 300 else (0, 140, 255) if secs < 600 else (0, 80, 255)
        row      = f"#{car_id:<4} S{slot_num:<4} {info['entry_time'].strftime('%H:%M:%S')}  {dur_str}"
        cv2.putText(panel, row, (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, color, 1, cv2.LINE_AA)
        y += 18
        if y > h - 140:
            break

    cv2.line(panel, (0, h - 130), (w, h - 130), (50, 50, 50), 1)
    cv2.putText(panel, "RECENT EXITS", (10, h - 112),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 100, 255), 1, cv2.LINE_AA)
    cv2.putText(panel, "ID   SLOT  ENTRY    EXIT     DURATION", (10, h - 95),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32, (100, 100, 100), 1, cv2.LINE_AA)
    cv2.line(panel, (0, h - 90), (w, h - 90), (40, 40, 40), 1)

    ey = h - 74
    for ex in list(recent_exits)[-5:]:
        secs    = int(ex['duration'].total_seconds())
        dur_str = f"{secs//3600:02d}:{(secs%3600)//60:02d}:{secs%60:02d}"
        row     = f"#{ex['car_id']:<4} S{ex['slot']:<4} {ex['entry'].strftime('%H:%M:%S')} {ex['exit'].strftime('%H:%M:%S')} {dur_str}"
        cv2.putText(panel, row, (10, ey),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (180, 180, 180), 1, cv2.LINE_AA)
        ey += 15


# ── Predict route ──────────────────────────────────────────────────────────────

@app.route("/predict", methods=["POST"])
def predict():
    if 'video_file' not in request.files:
        return jsonify({"error": "Video file required"}), 400

    video_file = request.files['video_file']
    video_path = f"Media/{video_file.filename}"
    video_file.save(video_path)

    cap = cv2.VideoCapture(video_path)

    polygon_option = request.form.get('polygon_option')
    if not polygon_option:
        return jsonify({"error": "Polygon option required"}), 400

    KalmanBoxTracker.count = 0
    tracker = Sort(max_age=3, min_hits=1, iou_threshold=0.3)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available.")
    device = "cuda"
    print(f"[Device] CUDA confirmed: {torch.cuda.get_device_name(0)}")
    print(f"[Device] GPU Memory   : {round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)} GB")

    classnames = []
    with open('classes.txt', 'r') as f:
        classnames = f.read().splitlines()

    yolo_model = YOLO('yolov11n_visdrone_model.pt')
    yolo_model.to(device)

    parking_polygons = car_park_coordinate(polygon_option)

    # Tracking state
    active_cars  = {}   # {car_id: {slot, entry_time}}
    recent_exits = []   # list of exit records
    firebase_counter = 0  # push every 30 frames to avoid overloading

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        now        = datetime.now()
        detections = np.empty((0, 5))
        results    = yolo_model(frame, stream=True, device=device, conf=0.4, iou=0.4)

        for info in results:
            for box in info.boxes:
                conf            = float(box.conf[0])
                classindex      = int(box.cls[0].item())
                object_detected = classnames[classindex]
                if object_detected in ('car', 'van', 'truck') and conf >= 0.4:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    detections = np.vstack((detections, np.array([x1, y1, x2, y2, conf])))

        track_result = tracker.update(detections)

        # Check occupied slots this frame
        occupied_spaces = set()
        occupied_slots  = {}  # {slot_idx: car_id}

        for result in track_result:
            x1, y1, x2, y2, obj_id = map(int, result)
            box_mid  = ((x1 + x2) // 2, (y1 + y2) // 2)
            slot_idx = is_parking_space_occupied(box_mid, parking_polygons)
            if slot_idx is not None:
                occupied_spaces.add(slot_idx)
                occupied_slots[slot_idx] = obj_id

        # Update entry times for new cars
        for slot_idx, car_id in occupied_slots.items():
            if car_id not in active_cars:
                active_cars[car_id] = {'slot': slot_idx, 'entry_time': now}
                print(f"[ENTRY] Car #{car_id} → Slot {slot_idx+1} at {now.strftime('%H:%M:%S')}")

        # Detect exits
        current_ids = set(occupied_slots.values())
        for car_id in list(active_cars.keys()):
            if car_id not in current_ids:
                info     = active_cars.pop(car_id)
                duration = now - info['entry_time']
                if duration.total_seconds() > 3:
                    log_exit(car_id, info['slot'], info['entry_time'], now)
                    recent_exits.append({
                        'car_id': car_id,
                        'slot':   info['slot'] + 1,
                        'entry':  info['entry_time'],
                        'exit':   now,
                        'duration': duration
                    })
                    print(f"[EXIT]  Car #{car_id} ← Slot {info['slot']+1} | {int(duration.total_seconds())}s")

        # Draw polygons
        for idx, polygon in enumerate(parking_polygons):
            color   = (0, 0, 255) if idx in occupied_spaces else (0, 255, 0)
            overlay = frame.copy()
            cv2.fillPoly(overlay, [polygon], color)
            cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
            cv2.polylines(frame, [polygon], True, color, 2)

        # Draw car boxes
        for result in track_result:
            x1, y1, x2, y2, obj_id = map(int, result)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)
            cv2.putText(frame, f'ID:{obj_id}', (x1 + 4, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, f'ID:{obj_id}', (x1 + 4, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

        # Stats
        total_spaces    = len(parking_polygons)
        occupied_count  = len(occupied_spaces)
        available_count = total_spaces - occupied_count

        cv2.putText(frame, f'Total Spaces = {total_spaces}',  (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, f'Total Spaces = {total_spaces}',  (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 229, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f'Occupied = {occupied_count}', (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, f'Occupied = {occupied_count}', (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f'Available = {available_count}', (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, f'Available = {available_count}', (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)

        # Push to Firebase every 30 frames
        firebase_counter += 1
        if firebase_counter >= 30:
            push_to_firebase(total_spaces, occupied_count, available_count, active_cars, now)
            firebase_counter = 0

        # Side panel
        video_display = cv2.resize(frame, (1020, 500))
        panel         = np.zeros((500, 380, 3), dtype=np.uint8)
        draw_side_panel(panel, active_cars, recent_exits)
        combined      = np.hstack((video_display, panel))

        cv2.imshow('Smart Parking Occupancy', combined)
        time.sleep(0.02)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    torch.cuda.empty_cache()
    print(f"[Done] Log saved to {LOG_FILE}")


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
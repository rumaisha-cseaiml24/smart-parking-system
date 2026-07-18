import cv2
import numpy as np
from ultralytics import YOLO
from collections import deque
import threading
import time

import firebase_admin
from firebase_admin import credentials, db

cred = credentials.Certificate("serviceAccountKey.json")
firebase_admin.initialize_app(cred, {
    'databaseURL': 'https://smartparking-e37ea-default-rtdb.firebaseio.com/'
})
print("Firebase connected ✓")

CAM_INDEX              = 0
CONFIDENCE             = 0.25
MODEL                  = "yolov8n.pt"
SMOOTH_FRAMES          = 7
DIFF_THRESH            = 22
DIFF_AREA              = 0.12
FIREBASE_PUSH_INTERVAL = 2.0

VEHICLE_CLASSES = {
    "car", "truck", "bus", "motorcycle", "bicycle",
    "motorbike", "van", "vehicle"
}

model = YOLO(MODEL)
print("YOLO loaded ✓")

STATE        = "auto_scan"
slots        = []
baselines    = []
slot_history = []

drawing    = False
draw_start = (0, 0)
temp_rect  = None

_last_pushed    = {}
_push_lock      = threading.Lock()
_last_push_time = 0.0


# ─────────────────────────────────────────────
# FIREBASE
# ─────────────────────────────────────────────
def _write_slot(slot_index, status, label, score):
    try:
        db.reference(f'SmartParking/slots/slot{slot_index + 1}').set({
            "slot_id":    slot_index + 1,
            "status":     status,
            "label":      label,
            "diff_score": score,
        })
    except Exception as e:
        print(f"[Firebase] slot write error: {e}")


def _write_summary(total, free, occupied):
    try:
        db.reference('SmartParking/summary').set({
            "total":    total,
            "free":     free,
            "occupied": occupied,
        })
    except Exception as e:
        print(f"[Firebase] summary write error: {e}")


def _delete_slot(slot_index):
    try:
        db.reference(f'SmartParking/slots/slot{slot_index + 1}').delete()
        print(f"[Firebase] deleted slot{slot_index + 1}")
    except Exception as e:
        print(f"[Firebase] delete error: {e}")


def sync_firebase_slots(new_count, old_count):
    """Delete Firebase entries for slots that no longer exist"""
    if old_count <= new_count:
        return
    for i in range(new_count, old_count):
        threading.Thread(
            target=_delete_slot,
            args=(i,),
            daemon=True
        ).start()


def push_to_firebase(slot_statuses):
    with _push_lock:
        for s in slot_statuses:
            idx    = s["index"]
            status = s["status"]
            if _last_pushed.get(idx) != status:
                threading.Thread(
                    target=_write_slot,
                    args=(idx, status, s["label"], s["score"]),
                    daemon=True
                ).start()
                _last_pushed[idx] = status

        total    = len(slot_statuses)
        occupied = sum(1 for s in slot_statuses if s["status"] == "Occupied")
        free     = total - occupied
        threading.Thread(
            target=_write_summary,
            args=(total, free, occupied),
            daemon=True
        ).start()


# ─────────────────────────────────────────────
# GRID DETECTION
# ─────────────────────────────────────────────
def find_paper(frame):
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur  = cv2.GaussianBlur(gray, (7, 7), 0)
    _, thresh = cv2.threshold(blur, 160, 255, cv2.THRESH_BINARY)
    kernel = np.ones((5, 5), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(thresh,
                                    cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 30000:
        return None
    x, y, w, h = cv2.boundingRect(largest)
    return (x, y, w, h)


def cluster_lines(values, gap=20):
    if not values:
        return []
    values = sorted(set(values))
    clusters, group = [], [values[0]]
    for v in values[1:]:
        if v - group[-1] < gap:
            group.append(v)
        else:
            clusters.append(int(np.mean(group)))
            group = [v]
    clusters.append(int(np.mean(group)))
    return clusters


def detect_slots_from_grid(frame):
    paper_rect = find_paper(frame)
    if paper_rect is None:
        return None, []

    px, py, pw, ph = paper_rect
    pad  = 8
    crop = frame[py + pad: py + ph - pad,
                 px + pad: px + pw - pad]

    gray  = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    blur  = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blur, 10, 35)
    kernel = np.ones((2, 2), np.uint8)
    edges  = cv2.dilate(edges, kernel, iterations=1)

    yolo_res = model(frame, verbose=False)
    for r in yolo_res:
        for box in r.boxes:
            if float(box.conf[0]) >= CONFIDENCE:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx1 = max(0, x1 - (px + pad))
                cy1 = max(0, y1 - (py + pad))
                cx2 = min(edges.shape[1], x2 - (px + pad))
                cy2 = min(edges.shape[0], y2 - (py + pad))
                if cx2 > cx1 and cy2 > cy1:
                    edges[cy1:cy2, cx1:cx2] = 0

    lines = cv2.HoughLinesP(edges, 1, np.pi / 180,
                             threshold=25,
                             minLineLength=pw // 6,
                             maxLineGap=40)

    h_vals = [0, ph - 2 * pad]
    v_vals = [0, pw - 2 * pad]

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            if angle < 15 or angle > 165:
                h_vals.append((y1 + y2) // 2)
            elif 75 < angle < 105:
                v_vals.append((x1 + x2) // 2)

    h_lines = sorted(cluster_lines(h_vals, gap=20))
    v_lines = sorted(cluster_lines(v_vals, gap=20))

    abs_slots = []
    for i in range(len(h_lines) - 1):
        for j in range(len(v_lines) - 1):
            sx = px + v_lines[j] + pad
            sy = py + h_lines[i] + pad
            sw = v_lines[j + 1] - v_lines[j]
            sh = h_lines[i + 1] - h_lines[i]
            if sw > 40 and sh > 40:
                abs_slots.append((sx, sy, sw, sh))

    return paper_rect, abs_slots


# ─────────────────────────────────────────────
# SLOT UTILS
# ─────────────────────────────────────────────
def crop_slot(frame, slot, margin=5):
    x, y, w, h = slot
    x1, y1 = x + margin, y + margin
    x2, y2 = x + w - margin, y + h - margin
    if x2 <= x1 or y2 <= y1:
        return None
    fh, fw = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(fw, x2), min(fh, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2]


def capture_baselines(frame, slots):
    bl = []
    for slot in slots:
        crop = crop_slot(frame, slot)
        if crop is not None:
            g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            g = cv2.GaussianBlur(g, (5, 5), 0)
            bl.append(g)
        else:
            bl.append(None)
    return bl


def pixel_diff_occupied(frame, slot, baseline):
    if baseline is None:
        return False, 0.0
    crop = crop_slot(frame, slot)
    if crop is None:
        return False, 0.0
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (5, 5), 0)
    if g.shape != baseline.shape:
        g = cv2.resize(g, (baseline.shape[1], baseline.shape[0]))
    diff = cv2.absdiff(g, baseline)
    frac = np.sum(diff > DIFF_THRESH) / diff.size
    return frac >= DIFF_AREA, round(frac, 2)


def get_detections(frame, results):
    items = []
    for r in results:
        for box in r.boxes:
            cls  = int(box.cls[0])
            conf = float(box.conf[0])
            if conf >= CONFIDENCE:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                items.append({
                    "bbox":   (x1, y1, x2-x1, y2-y1),
                    "center": ((x1+x2)//2, (y1+y2)//2),
                    "label":  model.names[cls],
                    "conf":   conf
                })
    return items


def yolo_in_slot(slot, detections):
    sx, sy, sw, sh = slot
    for d in detections:
        cx, cy = d["center"]
        if sx <= cx <= sx+sw and sy <= cy <= sy+sh:
            return True, d["label"]
    return False, None


# ─────────────────────────────────────────────
# MOUSE CALLBACK
# ─────────────────────────────────────────────
def mouse_cb2(event, x, y, flags, param):
    global drawing, draw_start, temp_rect, STATE

    if STATE != "manual_draw":
        return

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing    = True
        draw_start = (x, y)
        temp_rect  = None

    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        x0, y0    = draw_start
        temp_rect = (min(x0,x), min(y0,y), abs(x-x0), abs(y-y0))

    elif event == cv2.EVENT_LBUTTONUP:
        drawing  = False
        x0, y0   = draw_start
        rx, ry   = min(x0,x), min(y0,y)
        rw, rh   = abs(x-x0), abs(y-y0)
        if rw > 20 and rh > 20:
            slots.append((rx, ry, rw, rh))
            slot_history.append(deque(maxlen=SMOOTH_FRAMES))
            if baselines:
                baselines.append(None)
        temp_rect = None

    elif event == cv2.EVENT_RBUTTONDOWN:
        if not slots:
            return
        dists = [abs(sx+sw//2-x)+abs(sy+sh//2-y)
                 for (sx,sy,sw,sh) in slots]
        idx = int(np.argmin(dists))

        old_count = len(slots)
        slots.pop(idx)
        if idx < len(slot_history):
            slot_history.pop(idx)
        if idx < len(baselines):
            baselines.pop(idx)

        # ✅ delete from Firebase immediately
        threading.Thread(
            target=_delete_slot,
            args=(old_count - 1,),   # delete the last key (now stale)
            daemon=True
        ).start()

        # ✅ re-index _last_pushed
        new_pushed = {}
        for k, v in _last_pushed.items():
            if k < idx:
                new_pushed[k] = v
            elif k > idx:
                new_pushed[k - 1] = v
        _last_pushed.clear()
        _last_pushed.update(new_pushed)

        # ✅ update summary count immediately
        threading.Thread(
            target=_write_summary,
            args=(len(slots), len(slots), 0),
            daemon=True
        ).start()


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
cap = cv2.VideoCapture(CAM_INDEX)
if not cap.isOpened():
    print(f"ERROR: Cannot open camera {CAM_INDEX}")
    exit()

cv2.namedWindow("Smart Parking")
cv2.setMouseCallback("Smart Parking", mouse_cb2)

print("=" * 60)
print("AUTO:     Point at paper grid → press S to lock slots")
print("MANUAL:   Press M → left-drag boxes → Enter to confirm")
print("BASELINE: Press B with empty slots to capture baseline")
print("KEYS:     S=lock  M=manual  A=auto  B=baseline  R=reset  Q=quit")
print("=" * 60)

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    display = frame.copy()

    # ════════════════════════════════════════════════
    # AUTO SCAN
    # ════════════════════════════════════════════════
    if STATE == "auto_scan":
        paper_rect, preview_abs = detect_slots_from_grid(frame)

        if paper_rect:
            px, py, pw, ph = paper_rect
            cv2.rectangle(display, (px,py), (px+pw,py+ph),
                          (255,255,0), 2)

        for i, (x, y, w, h) in enumerate(preview_abs):
            cv2.rectangle(display, (x+3,y+3), (x+w-3,y+h-3),
                          (0,255,255), 1)
            cv2.putText(display, f"S{i+1}", (x+6,y+20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,255,255), 1)

        cv2.putText(display,
                    f"AUTO SCAN — {len(preview_abs)} slots found",
                    (10,30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (0,255,255), 2)
        cv2.putText(display, "S=Lock  M=Manual  Q=Quit",
                    (10,58), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (200,200,200), 1)

        cv2.imshow("Smart Parking", display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('s') and paper_rect and len(preview_abs) > 0:
            old_count    = len(slots)
            slots        = list(preview_abs)
            slot_history = [deque(maxlen=SMOOTH_FRAMES) for _ in slots]
            baselines    = []
            _last_pushed.clear()
            sync_firebase_slots(len(slots), old_count)
            STATE        = "baseline"
            print(f"Grid LOCKED — {len(slots)} slots.")
            print("Empty all slots → press B to capture baseline.")

        elif key == ord('m'):
            old_count    = len(slots)
            sync_firebase_slots(0, old_count)
            STATE        = "manual_draw"
            slots        = []
            slot_history = []
            baselines    = []
            _last_pushed.clear()

        elif key == ord('q'):
            break
        continue

    # ════════════════════════════════════════════════
    # MANUAL DRAW
    # ════════════════════════════════════════════════
    if STATE == "manual_draw":
        for i, (x, y, w, h) in enumerate(slots):
            cv2.rectangle(display, (x,y), (x+w,y+h), (0,255,255), 2)
            cv2.putText(display, f"S{i+1}", (x+6,y+22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,255), 2)

        if temp_rect:
            tx, ty, tw, th = temp_rect
            cv2.rectangle(display, (tx,ty), (tx+tw,ty+th),
                          (255,255,0), 1)

        cv2.putText(display,
                    f"MANUAL DRAW — {len(slots)} slots",
                    (10,30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (0,255,255), 2)
        cv2.putText(display,
                    "L-drag=add  R-click=remove  Enter=LOCK  A=auto  Q=quit",
                    (10,58), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (200,200,200), 1)

        cv2.imshow("Smart Parking", display)
        key = cv2.waitKey(1) & 0xFF

        if key == 13 and len(slots) > 0:
            slot_history = [deque(maxlen=SMOOTH_FRAMES) for _ in slots]
            baselines    = []
            _last_pushed.clear()
            STATE        = "baseline"
            print(f"Manual LOCKED — {len(slots)} slots.")
            print("Empty all slots → press B to capture baseline.")

        elif key == ord('a'):
            old_count    = len(slots)
            sync_firebase_slots(0, old_count)
            STATE        = "auto_scan"
            slots        = []
            slot_history = []
            baselines    = []
            _last_pushed.clear()

        elif key == ord('r'):
            old_count    = len(slots)
            sync_firebase_slots(0, old_count)
            slots        = []
            slot_history = []
            baselines    = []
            _last_pushed.clear()

        elif key == ord('q'):
            break
        continue

    # ════════════════════════════════════════════════
    # BASELINE
    # ════════════════════════════════════════════════
    if STATE == "baseline":
        for i, (x, y, w, h) in enumerate(slots):
            cv2.rectangle(display, (x,y), (x+w,y+h), (0,180,255), 2)
            cv2.putText(display, f"S{i+1}", (x+6,y+22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,180,255), 2)

        cv2.putText(display,
                    "EMPTY all slots → press B to capture baseline",
                    (10,35), cv2.FONT_HERSHEY_SIMPLEX,
                    0.62, (0,180,255), 2)

        cv2.imshow("Smart Parking", display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('b'):
            baselines = capture_baselines(frame, slots)
            STATE     = "track"
            print("Baseline captured! Tracking live.")

        elif key == ord('r'):
            old_count    = len(slots)
            sync_firebase_slots(0, old_count)
            STATE        = "auto_scan"
            slots        = []
            slot_history = []
            baselines    = []
            _last_pushed.clear()

        elif key == ord('q'):
            break
        continue

    # ════════════════════════════════════════════════
    # TRACK
    # ════════════════════════════════════════════════
    results    = model(frame, verbose=False)
    detections = get_detections(frame, results)

    for d in detections:
        vx, vy, vw, vh = d["bbox"]
        cx, cy         = d["center"]
        col = (0,100,255) if d["label"] in VEHICLE_CLASSES else (255,140,0)
        cv2.rectangle(display, (vx,vy), (vx+vw,vy+vh), col, 1)
        cv2.circle(display, (cx,cy), 4, col, -1)
        cv2.putText(display, f"{d['label']} {d['conf']:.0%}",
                    (vx, vy-5), cv2.FONT_HERSHEY_SIMPLEX,
                    0.38, col, 1)

    total         = len(slots)
    occupied      = 0
    slot_statuses = []

    for i, (x, y, w, h) in enumerate(slots):
        baseline     = baselines[i] if i < len(baselines) else None

        p_occ, score = pixel_diff_occupied(frame, (x,y,w,h), baseline)
        y_occ, y_lbl = yolo_in_slot((x,y,w,h), detections)

        raw_occ = p_occ or y_occ
        slot_history[i].append(raw_occ)
        is_occ  = sum(slot_history[i]) > len(slot_history[i]) // 2

        if is_occ:
            occupied += 1
            color  = (0, 0, 255)
            label  = y_lbl if y_lbl else "Occupied"
            status = "Occupied"
        else:
            color  = (0, 255, 0)
            label  = "Free"
            status = "Free"

        slot_statuses.append({
            "index":  i,
            "status": status,
            "label":  label,
            "score":  score,
        })

        cv2.rectangle(display, (x+2,y+2), (x+w-2,y+h-2), color, 2)
        cv2.putText(display, f"S{i+1}", (x+6,y+22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        cv2.putText(display, label, (x+6,y+44),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        cv2.putText(display, f"{score:.2f}", (x+6, y+h-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, color, 1)

    free = total - occupied

    now = time.time()
    if now - _last_push_time >= FIREBASE_PUSH_INTERVAL:
        push_to_firebase(slot_statuses)
        _last_push_time = now

    cv2.putText(display,
                f"Slots:{total}  Free:{free}  Occupied:{occupied}"
                "  |  B=Baseline  R=Reset  Q=Quit",
                (10,30), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255,255,255), 2, cv2.LINE_AA)
    cv2.putText(display, "FB: live",
                (10, display.shape[0]-12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,200,100), 1)

    cv2.imshow("Smart Parking", display)
    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

    if key == ord('b'):
        baselines = capture_baselines(frame, slots)
        print("Baseline recaptured.")

    if key == ord('r'):
        old_count    = len(slots)
        sync_firebase_slots(0, old_count)
        STATE        = "auto_scan"
        slots        = []
        slot_history = []
        baselines    = []
        _last_pushed.clear()
        print("Reset.")

cap.release()
cv2.destroyAllWindows()
print("Exited cleanly.")
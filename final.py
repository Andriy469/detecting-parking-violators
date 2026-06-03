import cv2
import numpy as np
import time
import json
from flask import Flask, render_template, Response, request, jsonify
from ultralytics import YOLO
import torch
import requests
import urllib.parse
import easyocr
import os
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|stimeout;5000000"
app = Flask(__name__)

cap = None
model = None
device = "CPU"
running = False
was_running = False

zone_mask = None
mask_points = []

tracked_wrong = {}              
next_wrong_id = 1
frame_count = 0
MAX_MISSING_FRAMES = 45        
DISTANCE_THRESHOLD = 70         

reader = None

def load_model():
    global model, device, reader
    model = YOLO("best2_0.pt")
    if torch.cuda.is_available():
        model = model.to("cuda")
        device = "CUDA"
    else:
        device = "CPU"
    reader = easyocr.Reader(['en'], gpu=(device == "CUDA"))

def create_mask_from_points():
    global zone_mask
    if not mask_points or len(mask_points) < 3 or cap is None or not cap.isOpened():
        zone_mask = None
        return
    ret, frame = cap.read()
    if not ret:
        zone_mask = None
        return
    h, w = frame.shape[:2]
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    mask = np.zeros((h, w), dtype=np.uint8)
    pts = np.array(mask_points, np.int32)
    cv2.fillPoly(mask, [pts], 255)
    zone_mask = mask

def open_video_source(source):
    global cap
    if cap is not None:
        cap.release()

    if isinstance(source, str) and source.startswith("rtsp://"):
        cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
    else:
        cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        raise RuntimeError("Не вдалося відкрити відеопотік")

def send_telegram_alert(image_buffer, caption):
    token = "8341797447:AAGNs2-q8kpSgcV6tJu4bJgZkFMOi_LtP08"  
    chat_id = "624317785"  
    url = f"https://api.telegram.org/bot{token}/sendPhoto"
    response = requests.post(url, {'chat_id': chat_id, 'caption': caption}, files={'photo': ('image.jpg', image_buffer, 'image/jpeg')})
    

def generate_frames():
    global cap, running, frame_count, tracked_wrong, next_wrong_id
    
    prev_time = time.time()
    fps = 0
    
    while running:
        frame_count += 1
        ret, frame = cap.read()
        if not ret:
            break
            
        results = model(frame, device="cuda" if device == "CUDA" else "cpu")
        
        total_cars = 0
        wrong_cars = 0
        
        current_objects = []
        
        for r in results[0].boxes:
            cls = int(r.cls[0])
            if cls not in [2, 3, 5, 7]:
                continue
                
            x1, y1, x2, y2 = map(int, r.xyxy[0])
            
            # фільтр дрібних об'єктів (прискорення)
            if (x2 - x1) * (y2 - y1) < 1500:
                continue
            
            total_cars += 1
            
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            
            # ───────── ШВИДКА перевірка ─────────
            is_wrong = False
            
            if zone_mask is not None:
                h, w = zone_mask.shape
                
                x1c = max(0, min(x1, w-1))
                x2c = max(0, min(x2, w))
                y1c = max(0, min(y1, h-1))
                y2c = max(0, min(y2, h))
                
                zone_crop = zone_mask[y1c:y2c, x1c:x2c]
                
                if zone_crop.size > 0:
                    inter_area = np.count_nonzero(zone_crop)
                    ratio = inter_area / zone_crop.size
                    
                    if ratio < 0.3:
                        is_wrong = True
            # ───────────────────────────────────
            
            current_objects.append((cx, cy, x1, y1, x2, y2, is_wrong))
        
        # ───────── ТРЕКІНГ ─────────
        matched = set()
        new_tracked = {}
        
        for cx, cy, x1, y1, x2, y2, is_wrong in current_objects:
            best_id = None
            best_dist = float('inf')
            
            for obj_id, data in tracked_wrong.items():
                if obj_id in matched:
                    continue
                prev_cx, prev_cy = data['cx'], data['cy']
                dist = ((cx - prev_cx)**2 + (cy - prev_cy)**2) ** 0.5
                if dist < best_dist and dist < DISTANCE_THRESHOLD:
                    best_dist = dist
                    best_id = obj_id
            
            if best_id is not None:
                matched.add(best_id)
                new_tracked[best_id] = tracked_wrong[best_id].copy()
                
                new_tracked[best_id].update({
                    'cx': cx,
                    'cy': cy,
                    'frame_seen': frame_count,
                    'bbox': (x1, y1, x2, y2)
                })

                # anti-flicker
                if is_wrong:
                    new_tracked[best_id]['wrong_frames'] += 1
                    
                    if new_tracked[best_id]['wrong_frames'] == 1:
                        new_tracked[best_id]['wrong_start_time'] = time.time()
                else:
                    new_tracked[best_id]['wrong_frames'] = 0
                    new_tracked[best_id]['wrong_start_time'] = None

                obj_id = best_id
            
            else:
                obj_id = next_wrong_id
                next_wrong_id += 1
                
                new_tracked[obj_id] = {
                    'cx': cx,
                    'cy': cy,
                    'frame_seen': frame_count,
                    'bbox': (x1, y1, x2, y2),
                    'first_seen_time': time.time(),
                    'wrong_start_time': time.time() if is_wrong else None,
                    'notified': False,
                    'fined': False,
                    'ocr_done': False,
                    'plate': None,
                    'wrong_frames': 1 if is_wrong else 0
                }
            
            # фінальне рішення
            if new_tracked[obj_id]['wrong_frames'] > 10:
                wrong_cars += 1
                color = (0, 0, 255)
                label = f"WRONG #{obj_id}"
            else:
                color = (0, 255, 0)
                label = f"CAR #{obj_id}"
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.circle(frame, (cx, cy), 5, color, -1)
            
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        tracked_wrong = new_tracked
        
        # ───────── OCR + Telegram ─────────
        now = time.time()
        for obj_id, data in tracked_wrong.items():
            if (
                    data['wrong_frames'] > 10 and
                    data['wrong_start_time'] is not None and
                    now - data['wrong_start_time'] > 60
                ):
                
                if not data['ocr_done']:
                    x1, y1, x2, y2 = data['bbox']
                    crop = frame[y1:y2, x1:x2]
                    
                    if crop.size > 0:
                        rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                        result = reader.readtext(rgb_crop)
                        
                        if result:
                            data['plate'] = ''.join([res[1] for res in result]).replace(' ', '')
                    
                    data['ocr_done'] = True
                
                if not data['notified'] and not data['fined']:
                    plate = data['plate'] if data['plate'] else 'Невідомо'
                    _, buffer = cv2.imencode('.jpg', frame)
                    caption = f"Машина стоїть довше 1 хвилини: #{obj_id}"
                    send_telegram_alert(buffer.tobytes(), caption)
                    data['notified'] = True
        
        # ───────── CLEANUP ─────────
        to_remove = []
        for obj_id, data in tracked_wrong.items():
            if frame_count - data['frame_seen'] > MAX_MISSING_FRAMES:
                to_remove.append(obj_id)
        for rid in to_remove:
            del tracked_wrong[rid]
        
        # ───────── HUD ─────────
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
        prev_time = curr_time
        
        h, w = frame.shape[:2]
        cv2.putText(frame, f"Cars: {total_cars}", (w - 250, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,0), 2)
        cv2.putText(frame, f"Wrong: {wrong_cars}", (w - 250, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
        cv2.putText(frame, f"Tracked: {len(tracked_wrong)}", (w - 250, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,165,0), 2)
        cv2.putText(frame, f"Device: {device}", (w - 250, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)
        cv2.putText(frame, f"FPS: {fps:.1f}", (w - 250, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
        
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    
    blank = np.zeros((480, 640, 3), np.uint8)
    _, buffer = cv2.imencode('.jpg', blank)
    
    yield (b'--frame\r\n'
           b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')


@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/zone')
def zone():
    global was_running
    was_running = running
    return render_template('zone.html')

@app.route('/zone_preview_full')
def zone_preview_full():
    if cap is None or not cap.isOpened():
        blank = np.zeros((480, 640, 3), np.uint8)
        _, buffer = cv2.imencode('.jpg', blank, [int(cv2.IMWRITE_JPEG_QUALITY), 98])
        return Response(buffer.tobytes(), mimetype='image/jpeg')
    
    ret, frame = cap.read()
    if not ret:
        frame = np.zeros((480, 640, 3), np.uint8)
    else:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    
    _, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 98])
    return Response(buffer.tobytes(), mimetype='image/jpeg')

@app.route('/start', methods=['POST'])
def start():
    global running, cap, frame_count, tracked_wrong, next_wrong_id
    
    if running:
        return "Потік вже запущено", 200
    
    source_type = request.form.get('source_type')
    source_value = request.form.get('source_value', '')
    
    try:
        if source_type == "1":
            open_video_source(source_value.strip())
        elif source_type == "2":
            index = int(source_value.strip() if source_value.strip() else "0")
            open_video_source(index)
        elif source_type == "3":
            open_video_source(source_value.strip())
        else:
            open_video_source(0)
        
        running = True
        frame_count = 0
        tracked_wrong = {}
        next_wrong_id = 1
        return "Потік запущено", 200
    
    except Exception as e:
        return str(e), 400

@app.route('/stop', methods=['POST'])
def stop():
    global running, cap
    running = False
    if cap is not None:
        cap.release()
        cap = None
    return "Потік зупинено", 200

@app.route('/save_zone', methods=['POST'])
def save_zone():
    global mask_points
    data = request.get_json()
    points = data.get('points', [])
    if len(points) < 3:
        return jsonify({"message": "Недостатньо точок"}), 400
    
    mask_points = [(int(p['x']), int(p['y'])) for p in points]
    create_mask_from_points()
    
    return jsonify({
        "message": "Зелена зона збережена!",
        "restart_stream": was_running
    })

@app.route('/get_wrong_cars', methods=['GET'])
def get_wrong_cars():
    now = time.time()
    wrongs = []
    
    for obj_id, data in tracked_wrong.items():
        if (
            data['wrong_frames'] > 10 and
            data['wrong_start_time'] is not None and
            now - data['wrong_start_time'] > 60 and
            not data['fined']
        ):
            wrongs.append({
                'id': obj_id,
                'time': int(now - data['wrong_start_time']),
                'plate': data['plate'] if data['plate'] else 'Невідомо'
            })
    
    return jsonify(wrongs)

@app.route('/mark_fined', methods=['POST'])
def mark_fined():
    data = request.get_json()
    obj_id = data.get('id')
    if obj_id in tracked_wrong:
        tracked_wrong[obj_id]['fined'] = True
        return jsonify({"message": "Позначено як оштрафовано"}), 200
    return jsonify({"message": "Не знайдено"}), 404

if __name__ == '__main__':
    load_model()
    app.run(host='0.0.0.0', port=5000, threaded=True, debug=False)
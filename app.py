import os
import json
import time
import hashlib
import cv2
import numpy as np
from decimal import Decimal
from datetime import date, datetime
from flask import Flask, render_template, request, jsonify, session
from groq import Groq
import urllib.request
from dotenv import load_dotenv
from sql_engine import generate_sql, run_query, get_databases, get_tables

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "super-secret-admin-key-123")
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

ADMIN_FILE = "admin_config.json"
MODELS_DIR = "face_models"
os.makedirs(MODELS_DIR, exist_ok=True)
YUNET_PATH = os.path.join(MODELS_DIR, "face_detection_yunet_2023mar.onnx")
SFACE_PATH = os.path.join(MODELS_DIR, "face_recognition_sface_2021dec.onnx")
FACES_DIR = "admin_faces"
os.makedirs(FACES_DIR, exist_ok=True)
FACE_MODEL_FILE = os.path.join(FACES_DIR, "admin.npy")

def get_ai_models():
    if not os.path.exists(YUNET_PATH):
        print("Downloading YuNet face detector...")
        urllib.request.urlretrieve(
            "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
            YUNET_PATH
        )
    if not os.path.exists(SFACE_PATH):
        print("Downloading SFace AI recognizer...")
        urllib.request.urlretrieve(
            "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
            SFACE_PATH
        )
    detector = cv2.FaceDetectorYN.create(YUNET_PATH, "", (320, 320))
    recognizer = cv2.FaceRecognizerSF.create(SFACE_PATH, "")
    return detector, recognizer
FACE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def hash_password(pwd):
    return hashlib.sha256(pwd.encode()).hexdigest()

def serialize_rows(rows):
    clean_rows = []
    for row in rows:
        clean_row = []
        for val in row:
            if isinstance(val, Decimal):
                clean_row.append(float(val))
            elif isinstance(val, (date, datetime)):
                clean_row.append(val.isoformat())
            else:
                clean_row.append(val)
        clean_rows.append(clean_row)
    return clean_rows

# --- OPENCV DIRECT CAMERA FUNCTIONS ---
def register_admin_face(username="admin"):
    feat_path = os.path.join(FACES_DIR, f"{username}.npy")
    detector, recognizer = get_ai_models()

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        return False, "Laptop camera open nahi ho paya!"

    win_name = "Admin Face Registration"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win_name, cv2.WND_PROP_TOPMOST, 1)

    features = []
    required_frames = 15
    start_time = time.time()

    try:
        while len(features) < required_frames:
            ret, frame = cap.read()
            if not ret:
                continue

            h, w, _ = frame.shape
            detector.setInputSize((w, h))
            _, faces = detector.detect(frame)

            if faces is not None and len(faces) == 1:
                face_align = recognizer.alignCrop(frame, faces[0])
                feat = recognizer.feature(face_align)
                features.append(feat)

                x, y, bw, bh = map(int, faces[0][:4])
                cv2.rectangle(frame, (x, y), (x+bw, y+bh), (0, 255, 0), 2)
                cv2.putText(frame, "Scanning Face...", (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            elif faces is not None and len(faces) > 1:
                cv2.putText(frame, "Sirf 1 person camera ke saamne aaye!", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            progress = int((len(features) / required_frames) * 100)
            bar_width = int((progress / 100) * 400)
            cv2.rectangle(frame, (20, 420), (420, 445), (50, 50, 50), -1)
            cv2.rectangle(frame, (20, 420), (20 + bar_width, 445), (0, 255, 0), -1)
            cv2.putText(frame, f"Registering Face: {progress}%", (20, 405),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            cv2.imshow(win_name, frame)
            if cv2.waitKey(60) & 0xFF == 27:
                return False, "Registration cancelled."
            if time.time() - start_time > 20:
                return False, "Face detect nahi hua (Timeout). Light me try karein."

        # Average embedding save karo
        avg_feature = np.mean(features, axis=0)
        np.save(feat_path, avg_feature)

        cv2.putText(frame, "FACE REGISTERED!", (140, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        cv2.imshow(win_name, frame)
        cv2.waitKey(1000)
        return True, f"Admin '{username}' registered successfully!"
    finally:
        cap.release()
        cv2.destroyAllWindows()


def verify_admin_face(username="admin"):
    feat_path = os.path.join(FACES_DIR, f"{username}.npy")
    if not os.path.exists(feat_path):
        return False, "Admin face data missing! Dobara register karein."

    saved_feature = np.load(feat_path)
    detector, recognizer = get_ai_models()

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        return False, "Laptop camera open nahi ho paya!"

    win_name = "Admin Face Login"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win_name, cv2.WND_PROP_TOPMOST, 1)

    match_count = 0
    mismatch_count = 0
    required_matches = 15
    start_time = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                continue

            h, w, _ = frame.shape
            detector.setInputSize((w, h))
            _, faces = detector.detect(frame)

            if faces is not None and len(faces) == 1:
                face_align = recognizer.alignCrop(frame, faces[0])
                live_feature = recognizer.feature(face_align)

                # Cosine similarity: >= 0.42 matlab strict same person
                score = recognizer.match(saved_feature, live_feature, cv2.FaceRecognizerSF_FR_COSINE)
                x, y, bw, bh = map(int, faces[0][:4])

                if score >= 0.42:
                    match_count += 1
                    color = (0, 255, 0)
                    text = f"Admin Matched ({int(score*100)}%)"
                else:
                    mismatch_count += 1
                    color = (0, 0, 255)
                    text = f"Unknown Person ({int(score*100)}%)"

                cv2.rectangle(frame, (x, y), (x+bw, y+bh), color, 2)
                cv2.putText(frame, text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            progress = min(100, int((match_count / required_matches) * 100))
            bar_width = int((progress / 100) * 400)
            cv2.rectangle(frame, (20, 420), (420, 445), (50, 50, 50), -1)
            cv2.rectangle(frame, (20, 420), (20 + bar_width, 445), (0, 255, 0), -1)
            cv2.putText(frame, f"Verifying Face: {progress}% (ESC to cancel)", (20, 405),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

            cv2.imshow(win_name, frame)

            if match_count >= required_matches:
                cv2.putText(frame, "ACCESS GRANTED!", (140, 240),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                cv2.imshow(win_name, frame)
                cv2.waitKey(1000)
                return True, f"Welcome Admin {username}! Full DB access unlocked."

            if mismatch_count >= 15:
                cv2.putText(frame, "ACCESS DENIED!", (150, 240),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                cv2.imshow(win_name, frame)
                cv2.waitKey(1200)
                return False, "You can't access! Aapka face registered Admin se match nahi hua."

            if cv2.waitKey(60) & 0xFF == 27:
                return False, "Verification cancelled."
            if time.time() - start_time > 15:
                return False, "You can't access (Face verify nahi ho paya)"
    finally:
        cap.release()
        cv2.destroyAllWindows()

# --- ROUTES ---
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/databases", methods=["GET"])
def list_databases():
    try:
        return jsonify({"databases": get_databases()})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/tables/<db_name>", methods=["GET"])
def list_tables(db_name):
    try:
        return jsonify({"tables": get_tables(db_name)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/admin/status", methods=["GET"])
def admin_status():
    return jsonify({
        "registered": os.path.exists(ADMIN_FILE) and os.path.exists(FACE_MODEL_FILE),
        "is_admin": session.get("is_admin", False)
    })

@app.route("/api/admin/register", methods=["POST"])
def admin_register():
    if os.path.exists(ADMIN_FILE) and os.path.exists(FACE_MODEL_FILE):
        return jsonify({"error": "Admin pehle se registered hai!"}), 400

    data = request.get_json()
    password = data.get("password", "").strip()
    if not password:
        return jsonify({"error": "Password zaroori hai!"}), 400

    ok, msg = register_admin_face()
    if not ok:
        return jsonify({"error": msg}), 400

    with open(ADMIN_FILE, "w") as f:
        json.dump({"password_hash": hash_password(password)}, f)

    session["is_admin"] = True
    return jsonify({"message": "Admin registered & logged in!"})

@app.route("/api/admin/login", methods=["POST"])
def admin_login():
    if not os.path.exists(ADMIN_FILE) or not os.path.exists(FACE_MODEL_FILE):
        return jsonify({"error": "Pehle Admin register karein!"}), 400

    data = request.get_json()
    password = data.get("password", "").strip()
    if not password:
        return jsonify({"error": "Password zaroori hai!"}), 400

    with open(ADMIN_FILE, "r") as f:
        admin_data = json.load(f)

    # 1. Pehle Password check hoga
    if hash_password(password) != admin_data["password_hash"]:
        return jsonify({"error": "You can't access (Wrong Password)"}), 403

    # 2. Password sahi hone par direct laptop camera se Face verify hoga
    ok, msg = verify_admin_face()
    if not ok:
        return jsonify({"error": msg}), 403

    session["is_admin"] = True
    return jsonify({"message": msg})

@app.route("/api/admin/logout", methods=["POST"])
def admin_logout():
    session["is_admin"] = False
    return jsonify({"message": "Admin mode logged out."})

@app.route("/api/query", methods=["POST"])
def handle_text_query():
    data = request.get_json()
    question = data.get("question", "").strip()
    db_name = data.get("db_name", "").strip()
    is_admin = session.get("is_admin", False)

    if not db_name and not is_admin:
        return jsonify({"error": "Pehle koi database select karein!"}), 400
    if not question:
        return jsonify({"error": "Sawal khali hai!"}), 400

    try:
        ai_res = generate_sql(question, db_name, is_admin=is_admin)
        if ai_res.get("type") == "chat":
            return jsonify({"type": "chat", "question": question, "message": ai_res.get("content")})

        sql = ai_res.get("content")
        cols, rows, msg = run_query(sql, db_name, is_admin=is_admin)
        return jsonify({
            "type": "sql",
            "question": question,
            "sql": sql,
            "columns": cols,
            "rows": serialize_rows(rows),
            "message": msg
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/voice", methods=["POST"])
def handle_voice_query():
    if "audio" not in request.files:
        return jsonify({"error": "Audio file nahi mili!"}), 400

    db_name = request.form.get("db_name", "").strip()
    is_admin = session.get("is_admin", False)

    if not db_name and not is_admin:
        return jsonify({"error": "Pehle koi database select karein!"}), 400

    audio_file = request.files["audio"]
    try:
        transcription = client.audio.transcriptions.create(
            file=("recording.webm", audio_file.read()),
            model="whisper-large-v3-turbo"
        )
        question = transcription.text.strip()

        ai_res = generate_sql(question, db_name, is_admin=is_admin)
        if ai_res.get("type") == "chat":
            return jsonify({"type": "chat", "question": question, "message": ai_res.get("content")})

        sql = ai_res.get("content")
        cols, rows, msg = run_query(sql, db_name, is_admin=is_admin)
        return jsonify({
            "type": "sql",
            "question": question,
            "sql": sql,
            "columns": cols,
            "rows": serialize_rows(rows),
            "message": msg
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True, port=5000)
# ==============================================================
# ✅ Final CerviScan Backend (AI + MySQL + Patient Save + Prediction + History)
# ==============================================================

import os
import ssl
import socket
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from tensorflow.keras.models import load_model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.layers import GlobalAveragePooling2D, Dropout, Dense
from tensorflow.keras import models
from PIL import Image
import mysql.connector
from mysql.connector import Error
import bcrypt

# SSL Fix (for macOS Python 3.13)
ssl._create_default_https_context = ssl._create_unverified_context

app = Flask(__name__)
CORS(app)

# MySQL Configuration
db_config = {
    "host": "localhost",
    "user": "root",
    "password": "vickymelwin123",   # Change this if needed
    "database": "cerviscan_db"
}

# Database connection test (optional)
try:
    test_db = mysql.connector.connect(**db_config)
    test_db.close()
    print("✅ Connected to MySQL Database successfully!")
except Exception as e:
    print("❌ Database connection test failed:", e)

# Model loading config
MODEL_PATH = "/Users/vickymelwin/Documents/CerviScan_backend copy/models/CRIB_model_mobilenet_finetuned_compatible.keras"
WEIGHTS_PATH = "/Users/vickymelwin/Documents/CerviScan_backend copy/models/CRIB_finetuned.weights.h5"

try:
    print(f"🔍 Attempting to load fine-tuned model from: {MODEL_PATH}")
    model = load_model(MODEL_PATH, compile=False)
    print("✅ Fine-tuned model loaded successfully!")
except Exception as e:
    print(f"⚠️ .keras model load failed ({e}) — rebuilding MobileNetV2...")
    base_model = MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights="imagenet")
    base_model.trainable = True

    model = models.Sequential([
        base_model,
        GlobalAveragePooling2D(),
        Dropout(0.3),
        Dense(128, activation="relu"),
        Dropout(0.3),
        Dense(4, activation="softmax")
    ])
    print("✅ Model rebuilt manually (weights not yet loaded).")

    if os.path.exists(WEIGHTS_PATH):
        try:
            model.load_weights(WEIGHTS_PATH)
            print("✅ Fine-tuned weights loaded successfully!")
        except Exception as we:
            print("⚠️ Failed loading weights:", we)
    else:
        print(f"⚠️ Weights file not found: {WEIGHTS_PATH}")

# Warm-up model
try:
    print("⚙️ Warming up model...")
    _ = model.predict(np.zeros((1, 224, 224, 3)))
    print("✅ Model ready!\n")
except Exception as e:
    print("⚠️ Model warm-up failed:", e)

CLASS_LABELS = ["BICRIB", "LEFT", "NORMAL", "RIGHT"]

# -----------------------
# SIGNUP
# -----------------------
@app.route("/signup", methods=["POST"])
def signup():
    conn = None
    cursor = None
    try:
        data = request.get_json(force=True)
        name = data.get("name")
        email = data.get("email")
        password = data.get("password")

        if not all([name, email, password]):
            return jsonify({"success": False, "message": "Missing fields"}), 400

        conn = mysql.connector.connect(**db_config)
        cursor = conn.cursor(dictionary=True)

        cursor.execute("SELECT * FROM users WHERE email = %s", (email,))
        if cursor.fetchone():
            return jsonify({"success": False, "message": "Email already registered"}), 409

        hashed_pw = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")
        cursor.execute("INSERT INTO users (name, email, password) VALUES (%s, %s, %s)", (name, email, hashed_pw))
        conn.commit()

        return jsonify({"success": True, "message": "Signup successful!"})
    except Exception as e:
        print("❌ Signup Error:", str(e))
        return jsonify({"success": False, "message": str(e)}), 500
    finally:
        if cursor:
            cursor.close()
        if conn and conn.is_connected():
            conn.close()

# -----------------------
# LOGIN
# -----------------------
@app.route("/login", methods=["POST"])
def login():
    conn = None
    cursor = None
    try:
        data = request.get_json(force=True)
        email = data.get("email")
        password = data.get("password")

        if not all([email, password]):
            return jsonify({"success": False, "message": "Missing email/password"}), 400

        conn = mysql.connector.connect(**db_config)
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT * FROM users WHERE email = %s", (email,))
        user = cursor.fetchone()

        if user and bcrypt.checkpw(password.encode("utf-8"), user["password"].encode("utf-8")):
            # don't return password
            user.pop("password", None)
            return jsonify({"success": True, "message": "Login successful!", "user": user})
        else:
            return jsonify({"success": False, "message": "Invalid email or password"}), 401
    except Exception as e:
        print("❌ Login Error:", str(e))
        return jsonify({"success": False, "message": str(e)}), 500
    finally:
        if cursor:
            cursor.close()
        if conn and conn.is_connected():
            conn.close()

# -----------------------
# SAVE PATIENT
# -----------------------
@app.route("/save_patient", methods=["POST"])
def save_patient():
    conn = None
    cursor = None
    try:
        data = request.get_json(force=True)
        name = data.get("name")
        age = data.get("age")
        gender = data.get("gender")
        case_id = data.get("case_id")

        if not all([name, age, gender, case_id]):
            return jsonify({"success": False, "message": "All fields are required!"}), 400

        conn = mysql.connector.connect(**db_config)
        cursor = conn.cursor(dictionary=True)
        query = "INSERT INTO patients (name, age, gender, case_id) VALUES (%s, %s, %s, %s)"
        cursor.execute(query, (name, age, gender, case_id))
        conn.commit()

        print(f"✅ Patient '{name}' saved successfully.")
        return jsonify({"success": True, "message": "Patient details saved successfully!"})
    except Exception as e:
        print("❌ Error saving patient:", e)
        return jsonify({"success": False, "message": str(e)}), 500
    finally:
        if cursor:
            cursor.close()
        if conn and conn.is_connected():
            conn.close()

# -----------------------
# GET PATIENTS
# -----------------------
@app.route("/get_patients", methods=["GET"])
def get_patients():
    conn = None
    cursor = None
    try:
        conn = mysql.connector.connect(**db_config)
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT * FROM patients ORDER BY date DESC")
        data = cursor.fetchall()
        return jsonify(data)
    except Exception as e:
        print("❌ Error fetching patients:", e)
        return jsonify({"error": str(e)}), 500
    finally:
        if cursor:
            cursor.close()
        if conn and conn.is_connected():
            conn.close()

# -----------------------
# GET SCAN HISTORY
# -----------------------
@app.route("/get_history", methods=["GET"])
def get_history():
    conn = None
    cursor = None
    try:
        conn = mysql.connector.connect(**db_config)
        cursor = conn.cursor(dictionary=True)
        cursor.execute("""
            SELECT id, patient_name, age, gender, case_id, result, side, date 
            FROM scan_history ORDER BY date DESC
        """)
        data = cursor.fetchall()

        # Convert datetime to string
        for row in data:
            if row.get("date") is not None:
                try:
                    row["date"] = str(row["date"])
                except Exception:
                    row["date"] = None

        return jsonify(data)
    except Exception as e:
        print("❌ Error fetching scan history:", e)
        return jsonify({"error": str(e)}), 500
    finally:
        if cursor:
            cursor.close()
        if conn and conn.is_connected():
            conn.close()

# -----------------------
# PREDICTION
# -----------------------
@app.route("/predict/image", methods=["POST"])
def predict_image():
    conn = None
    cursor = None
    try:
        if "image" not in request.files:
            return jsonify({"error": "No image file provided!"}), 400

        # Get patient info
        name = request.form.get("patient_name", "Unknown")
        age = request.form.get("age", "0")
        gender = request.form.get("gender", "Unknown")
        case_id = request.form.get("case_id", "N/A")

        # Preprocess image
        img_file = request.files["image"]
        img = Image.open(img_file.stream).convert("RGB").resize((224, 224))
        img_array = np.expand_dims(np.asarray(img, dtype=np.float32), axis=0)
        img_array = preprocess_input(img_array)

        # Prediction
        predictions = model.predict(img_array)
        pred_class = int(np.argmax(predictions, axis=1)[0])
        confidence = float(np.max(predictions)) * 100.0
        predicted_label = CLASS_LABELS[pred_class]

        if predicted_label == "LEFT":
            result, side = "Cervical Rib Detected", "Left"
        elif predicted_label == "RIGHT":
            result, side = "Cervical Rib Detected", "Right"
        elif predicted_label == "BICRIB":
            result, side = "Cervical Rib Detected", "Bilateral"
        else:
            result, side = "No Cervical Rib", "None"

        message = f"{side.upper()} side detected ({confidence:.2f}%)"

        # Save to DB
        conn = mysql.connector.connect(**db_config)
        cursor = conn.cursor(dictionary=True)
        query = """
            INSERT INTO scan_history (patient_name, age, gender, case_id, result, side)
            VALUES (%s, %s, %s, %s, %s, %s)
        """
        cursor.execute(query, (name, age, gender, case_id, result, side))
        conn.commit()

        print(f"✅ Scan record saved: {name}, {result}, {side}")

        return jsonify({
            "status": "success",
            "message": message,
            "patient_name": name,
            "age": age,
            "gender": gender,
            "case_id": case_id,
            "result": result,
            "side": side,
            "confidence": round(confidence, 2)
        })
    except Exception as e:
        # Always return JSON on errors
        print("🔥 Prediction Error:", str(e))
        return jsonify({"error": str(e)}), 500
    finally:
        if cursor:
            cursor.close()
        if conn and conn.is_connected():
            conn.close()

# Run Flask server
if __name__ == "__main__":
    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    print("\n🚀 CerviScan backend running at:")
    print(f"   🖥  Localhost:  http://127.0.0.1:5001")
    print(f"   📱 iOS Simulator:  http://127.0.0.1:5001")
    print(f"   📡 Real iPhone:   http://{local_ip}:5001\n")
    app.run(host="0.0.0.0", port=5001, debug=False)

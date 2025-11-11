import requests
import json
import os
import time

# --- Backend URL (Update if needed) ---
BASE_URL = "http://127.0.0.1:5001"

# --- Full image path (from your message) ---
IMAGE_PATH = "/Users/vickymelwin/Downloads/CerviScan_backend/sample.png"

# --- 1️⃣ Health Check ---
def test_health():
    print("🧠 Checking /health endpoint...")
    try:
        response = requests.get(f"{BASE_URL}/", timeout=10)
        print("✅ Health response:", response.json())
    except Exception as e:
        print("❌ Health check failed:", e)

# --- 2️⃣ Image Prediction ---
def test_image_prediction():
    print("\n🖼️ Testing /predict/image endpoint...")

    image_path = IMAGE_PATH

    if not os.path.exists(image_path):
        print(f"❌ File not found: {image_path}")
        print("💡 Tip: Double-check the path and extension.")
        return

    try:
        with open(image_path, "rb") as img:
            files = {"image": img}
            print(f"📤 Uploading image to {BASE_URL}/predict/image ...")
            start_time = time.time()
            response = requests.post(f"{BASE_URL}/predict/image", files=files, timeout=60)
            end_time = time.time()

        if response.status_code == 200:
            print("✅ Prediction successful!")
            print(json.dumps(response.json(), indent=2))
            print(f"⏱️ Time taken: {end_time - start_time:.2f} seconds\n")
        else:
            print(f"❌ Server responded with status {response.status_code}: {response.text}")
    except Exception as e:
        print("❌ Image prediction failed:", e)

# --- 3️⃣ JSON Prediction ---
def test_json_prediction():
    print("\n📦 Testing /predict/json with sample input...")
    try:
        # Create a fake image-shaped input just for validation
        import numpy as np
        sample_input = {"input": np.random.rand(1, 224, 224, 3).tolist()}

        start_time = time.time()
        response = requests.post(
            f"{BASE_URL}/predict/json",
            data=json.dumps(sample_input),
            headers={"Content-Type": "application/json"},
            timeout=20
        )
        end_time = time.time()

        if response.status_code == 200:
            print("✅ JSON prediction successful!")
            print(json.dumps(response.json(), indent=2))
            print(f"⏱️ Time taken: {end_time - start_time:.2f} seconds\n")
        else:
            print(f"❌ Server responded with status {response.status_code}: {response.text}")
    except Exception as e:
        print("❌ JSON prediction failed:", e)

# --- Run all tests ---
if __name__ == "__main__":
    print("🚀 Running CerviScan API test...\n")

    test_health()
    test_image_prediction()
    test_json_prediction()

    print("\n✅ All tests completed!")

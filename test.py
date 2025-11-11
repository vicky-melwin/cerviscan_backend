import requests
import json

# Change if your Flask app runs on a different host or port
BASE_URL = "http://127.0.0.1:5000"

# ---- 1. Test health endpoint ----
print("🔍 Testing /health ...")
resp = requests.get(f"{BASE_URL}/health")
print("Status:", resp.status_code)
print("Response:", resp.json())

# ---- 2. Test image prediction ----
print("\n🖼️ Testing /predict/image ...")
image_path = "test.jpg"  # put a small test image in your CERVICAL folder
with open(image_path, "rb") as img:
    files = {"image": img}
    resp = requests.post(f"{BASE_URL}/predict/image", files=files)
    print("Status:", resp.status_code)
    print("Response:", resp.json())

# ---- 3. Test JSON input prediction ----
print("\n📊 Testing /predict/json ...")
json_data = {"input": [[0.1, 0.2, 0.3, 0.4]]}
resp = requests.post(f"{BASE_URL}/predict/json",
                     data=json.dumps(json_data),
                     headers={"Content-Type": "application/json"})
print("Status:", resp.status_code)
print("Response:", resp.json())

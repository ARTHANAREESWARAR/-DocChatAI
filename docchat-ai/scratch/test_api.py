import requests
import json

url = "http://localhost:8000/predict"
payload = {"comment": "You are a very nice person!"}
try:
    response = requests.post(url, json=payload, timeout=300)
    print(f"Status Code: {response.status_code}")
    print(f"Response: {response.json()}")
except Exception as e:
    print(f"Error: {e}")

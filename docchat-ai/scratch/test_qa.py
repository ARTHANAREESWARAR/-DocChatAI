import requests
import json

url = "http://localhost:8000/ask"
payload = {
    "document": "DocChat AI is an assistant developed for Daivtech. It supports PDF and TXT files.",
    "question": "Who was DocChat AI developed for?"
}
try:
    response = requests.post(url, json=payload, timeout=300)
    print(f"Status Code: {response.status_code}")
    print(f"Response: {response.json()}")
except Exception as e:
    print(f"Error: {e}")

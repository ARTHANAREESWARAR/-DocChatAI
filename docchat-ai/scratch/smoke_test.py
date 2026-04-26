"""End-to-end smoke test for the DocChat AI API."""
import sys
import requests

API = "http://localhost:8000"
PASS = "\033[92mPASS\033[0m"
FAIL = "\033[91mFAIL\033[0m"
failures = 0

def check(name, condition, detail=""):
    global failures
    status = PASS if condition else FAIL
    print(f"  [{status}] {name}" + (f" — {detail}" if detail else ""))
    if not condition:
        failures += 1

print("\n=== DocChat AI — End-to-End Smoke Test ===\n")

# 1. Health check
try:
    r = requests.get(f"{API}/health", timeout=5)
    h = r.json()
    check("Health endpoint returns 200",        r.status_code == 200)
    check("model_loaded is True",               h.get("model_loaded") is True)
    check("device field present",               "device" in h)
    check("fine_tuned field present",           "fine_tuned" in h)
    print(f"       device={h.get('device')}, fine_tuned={h.get('fine_tuned')}")
except Exception as e:
    check("Health endpoint reachable", False, str(e))

print()

# 2. Toxicity — safe comment
try:
    r = requests.post(f"{API}/predict", json={"comment": "You are so kind and helpful!"}, timeout=120)
    d = r.json()
    check("Toxicity endpoint returns 200",      r.status_code == 200, str(r.status_code))
    check("Response has 'label'",               "label" in d)
    check("Response has 'confidence'",          "confidence" in d)
    check("Response has 'explanation'",         "explanation" in d)
    check("Safe comment labelled 'safe'",       d.get("label") == "safe", f"got '{d.get('label')}'")
except Exception as e:
    check("Toxicity endpoint reachable", False, str(e))

print()

# 3. Toxicity — toxic comment
try:
    r = requests.post(f"{API}/predict", json={"comment": "I hate you, you are an idiot!"}, timeout=120)
    d = r.json()
    check("Toxic comment labelled 'toxic'",     d.get("label") == "toxic", f"got '{d.get('label')}'")
except Exception as e:
    check("Toxicity (toxic) endpoint reachable", False, str(e))

print()

# 4. Toxicity — empty input should return 422
try:
    r = requests.post(f"{API}/predict", json={"comment": ""}, timeout=10)
    check("Empty comment returns 422",          r.status_code == 422, str(r.status_code))
except Exception as e:
    check("Empty comment edge case", False, str(e))

print()

# 5. Document Q&A
doc = "DocChat AI was developed for Daivtech Solutions. It uses TinyLlama-1.1B fine-tuned with LoRA."
try:
    r = requests.post(f"{API}/ask", json={"document": doc, "question": "Who was DocChat AI developed for?"}, timeout=180)
    d = r.json()
    check("Q&A endpoint returns 200",           r.status_code == 200, str(r.status_code))
    check("Response has 'answer'",              "answer" in d)
    check("Answer is non-empty",                bool(d.get("answer", "").strip()))
    print(f"       Answer: {d.get('answer', '')[:100]}")
except Exception as e:
    check("Q&A endpoint reachable", False, str(e))

print()

# 6. Q&A — empty document should return 422
try:
    r = requests.post(f"{API}/ask", json={"document": "", "question": "What is this?"}, timeout=10)
    check("Empty document returns 422",         r.status_code == 422, str(r.status_code))
except Exception as e:
    check("Empty document edge case", False, str(e))

print()
print(f"=== Result: {failures} failure(s) ===\n")
sys.exit(failures)

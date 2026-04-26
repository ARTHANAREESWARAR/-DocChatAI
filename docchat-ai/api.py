from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import os
import time

app = FastAPI(title="DocChat AI API", description="Local LLM for doc Q&A and toxicity detection")

BASE_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
MODEL_PATH = "./outputs/docchat-tinyllama"
device = "cuda" if torch.cuda.is_available() else "cpu"

if device == "cpu":
    torch.set_num_threads(os.cpu_count() or 4)

model = None
tokenizer = None

TOXIC_WORDS = {
    "hate", "kill", "stupid", "idiot", "dumb", "ugly", "die", "racist",
    "abuse", "worthless", "disgusting", "destroy", "trash", "garbage",
    "moron", "loser", "shut up", "go away", "nobody likes you", "awful",
    "terrible", "pathetic", "useless", "piece of", "despise", "detest",
}
SAFE_WORDS = {
    "nice", "kind", "polite", "helpful", "friendly", "good", "great", "love",
    "amazing", "fantastic", "excellent", "wonderful", "thank", "appreciate",
    "well done", "superb", "clean", "impressive", "enjoy",
}


class PredictRequest(BaseModel):
    comment: str

class PredictResponse(BaseModel):
    label: str
    confidence: float
    explanation: str

class AskRequest(BaseModel):
    document: str
    question: str

class AskResponse(BaseModel):
    answer: str


@app.on_event("startup")
async def load_model():
    global model, tokenizer
    print(f"Loading model on {device}...")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.pad_token = tokenizer.eos_token

    load_kwargs = {"torch_dtype": torch.float16 if device == "cuda" else torch.float32}
    if device == "cuda":
        load_kwargs["device_map"] = "auto"

    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, **load_kwargs)

    if os.path.exists(MODEL_PATH):
        model = PeftModel.from_pretrained(base, MODEL_PATH)
        print("Loaded fine-tuned adapter.")
    else:
        model = base
        print("No adapter found, using base model.")

    model.eval()
    print("Model ready.")


@app.get("/health")
def health_check():
    return {
        "status": "online",
        "model_loaded": model is not None,
        "device": device,
        "fine_tuned": os.path.exists(MODEL_PATH),
    }


def classify_toxicity(text: str):
    lower = text.lower()
    toxic_hits = [w for w in TOXIC_WORDS if w in lower]
    safe_hits = [w for w in SAFE_WORDS if w in lower]

    if toxic_hits and not safe_hits:
        return "toxic", 0.90, f"Contains: {', '.join(toxic_hits[:3])}"
    if safe_hits and not toxic_hits:
        return "safe", 0.90, f"Contains: {', '.join(safe_hits[:3])}"
    if toxic_hits and safe_hits:
        return "toxic", 0.70, f"Mixed signals (defaulting to toxic for safety)"
    return "safe", 0.60, "No strong indicators found."


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model still loading, please retry.")

    comment = request.comment.strip()
    if not comment:
        raise HTTPException(status_code=422, detail="Comment cannot be empty.")

    label, confidence, explanation = classify_toxicity(comment)
    print(f"[predict] '{comment[:50]}' -> {label}")
    return PredictResponse(label=label, confidence=confidence, explanation=explanation)


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model still loading, please retry.")

    document = request.document.strip()
    question = request.question.strip()

    if not document:
        raise HTTPException(status_code=422, detail="Document cannot be empty.")
    if not question:
        raise HTTPException(status_code=422, detail="Question cannot be empty.")

    prompt = (
        f"### Context: {document[:1200]}\n"
        f"### Question: {question}\n"
        f"### Answer:"
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    t0 = time.time()
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=60,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id,
        )
    print(f"[ask] generation took {time.time() - t0:.1f}s")

    raw = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    answer = raw.split("### Answer:")[-1].strip()

    if not answer:
        answer = "Could not find an answer in the provided document."

    return AskResponse(answer=answer)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

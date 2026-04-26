import argparse
import json
import os
import torch
from transformers import pipeline


def generate_qa_pairs(text: str, model_name: str, num: int) -> list:
    print(f"Loading {model_name}...")
    gen = pipeline(
        "text-generation",
        model=model_name,
        device_map="auto",
        model_kwargs={
            "low_cpu_mem_usage": True,
            "torch_dtype": torch.float16 if torch.cuda.is_available() else torch.float32,
        },
    )

    prompt = (
        f"Read this document and generate {num} Q&A pairs.\n"
        f"Output as JSON array: [{{'q': '...', 'a': '...'}}]\n\n"
        f"Document:\n{text[:2000]}\n\nJSON:"
    )

    messages = [
        {"role": "system", "content": "Generate Q&A pairs from documents. Output only valid JSON."},
        {"role": "user", "content": prompt},
    ]

    out = gen(messages, max_new_tokens=600, do_sample=True, temperature=0.7)
    generated = out[0]["generated_text"][-1]["content"]

    pairs = []
    try:
        start = generated.find("[")
        end = generated.rfind("]") + 1
        if start != -1 and end > start:
            raw = json.loads(generated[start:end])
            for p in raw:
                if "q" in p and "a" in p:
                    pairs.append({"doc": text, "q": p["q"], "a": p["a"]})
        else:
            print("WARNING: Could not find JSON array in output")
    except json.JSONDecodeError as e:
        print(f"WARNING: JSON parse error - {e}")

    return pairs[:num]


def main():
    parser = argparse.ArgumentParser(description="Generate Q&A training data from a document.")
    parser.add_argument("--input", required=True, help="Input text file")
    parser.add_argument("--output", default="data/synthetic_qa.jsonl", help="Output JSONL file")
    parser.add_argument("--num", type=int, default=5, help="Number of pairs to generate")
    parser.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Input file not found: {args.input}")
        return

    with open(args.input, encoding="utf-8") as f:
        text = f.read().strip()

    if not text:
        print("Input file is empty.")
        return

    pairs = generate_qa_pairs(text, model_name=args.model, num=args.num)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "a", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")

    print(f"Wrote {len(pairs)} pairs to {args.output}")


if __name__ == "__main__":
    main()

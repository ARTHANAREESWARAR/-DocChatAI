import argparse
import json
import sys
import numpy as np
from evaluate import load
from sklearn.metrics import f1_score, classification_report


def run_eval(results_file: str):
    try:
        with open(results_file, encoding="utf-8") as f:
            results = [json.loads(line) for line in f if line.strip()]
    except FileNotFoundError:
        print(f"File not found: {results_file}")
        sys.exit(1)

    if not results:
        print("Results file is empty.")
        sys.exit(1)

    qa = [r for r in results if r.get("type") == "qa"]
    tox = [r for r in results if r.get("type") == "toxicity"]

    if tox:
        refs = [r["reference"] for r in tox]
        preds = [r["prediction"] for r in tox]
        f1 = f1_score(refs, preds, average="weighted", zero_division=0)
        print(f"\n--- Toxicity (n={len(tox)}) ---")
        print(f"Weighted F1: {f1:.4f}")
        print(classification_report(refs, preds, zero_division=0))
    else:
        print("No toxicity samples found.")

    if qa:
        refs = [r["reference"] for r in qa]
        preds = [r["prediction"] for r in qa]
        rouge = load("rouge")
        scores = rouge.compute(predictions=preds, references=refs)
        print(f"\n--- Q&A (n={len(qa)}) ---")
        print(f"ROUGE-1:  {scores['rouge1']:.4f}")
        print(f"ROUGE-2:  {scores['rouge2']:.4f}")
        print(f"ROUGE-L:  {scores['rougeL']:.4f}")

        try:
            bs = load("bertscore")
            bert = bs.compute(predictions=preds, references=refs, lang="en")
            print(f"BERTScore F1: {np.mean(bert['f1']):.4f}")
        except Exception as e:
            print(f"BERTScore skipped: {e}")
    else:
        print("No Q&A samples found.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", default="data/eval_results.jsonl")
    args = parser.parse_args()
    run_eval(args.file)

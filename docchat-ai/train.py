import os
import torch
from datasets import load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import SFTTrainer

BASE_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
OUTPUT_DIR = "./outputs/docchat-tinyllama"
DATA_FILE = "data/train.jsonl"

LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
MAX_SEQ_LEN = 512
NUM_EPOCHS = 3
BATCH_SIZE = 1
GRAD_ACCUM = 8
LR = 2e-4


def format_sample(sample: dict) -> str:
    if "doc" in sample:
        return (
            f"### Context: {sample['doc']}\n"
            f"### Question: {sample['q']}\n"
            f"### Answer: {sample['a']}"
        )
    else:
        return (
            f"### Comment: {sample['comment']}\n"
            f"### Output: {sample['label']}"
        )


def train():
    use_gpu = torch.cuda.is_available()
    print(f"Training on {'GPU' if use_gpu else 'CPU'}")

    if not os.path.exists(DATA_FILE):
        print(f"Training data not found at {DATA_FILE}")
        print("Run: uv run python data_gen.py --input data/sample_doc.txt --num 20")
        return

    bnb_config = None
    if use_gpu:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

    print("Loading base model...")
    model_kwargs = {}
    if use_gpu:
        model_kwargs["quantization_config"] = bnb_config
        model_kwargs["device_map"] = "auto"
    else:
        model_kwargs["torch_dtype"] = torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, trust_remote_code=True, **model_kwargs
    )
    model.config.use_cache = False

    if use_gpu:
        model = prepare_model_for_kbit_training(model)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    dataset = load_dataset("json", data_files=DATA_FILE, split="train")
    print(f"Loaded {len(dataset)} samples")

    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
    )

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        optim="paged_adamw_32bit" if use_gpu else "adamw_torch",
        save_steps=50,
        logging_steps=10,
        learning_rate=LR,
        weight_decay=0.001,
        fp16=use_gpu,
        bf16=False,
        max_grad_norm=0.3,
        warmup_ratio=0.03,
        group_by_length=True,
        lr_scheduler_type="cosine",
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        peft_config=lora_config,
        formatting_func=format_sample,
        max_seq_length=MAX_SEQ_LEN,
        tokenizer=tokenizer,
        args=training_args,
    )

    print("Starting training...")
    trainer.train()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    trainer.model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    train()

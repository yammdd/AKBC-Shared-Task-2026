import subprocess
import os

TRAIN_PATH = "data/train.jsonl"
VAL_PATH = "data/val.jsonl"

tasks = [
    # (TRAIN_PATH, "pred/train_base_qwen25-7b.jsonl"),
    # (TRAIN_PATH, "pred/train_cot_qwen25-7b.jsonl"),
    # (TRAIN_PATH, "pred/train_base_llama-3.1-8b.jsonl"),
    # (TRAIN_PATH, "pred/train_cot_llama-3.1-8b.jsonl"),
    (VAL_PATH, "pred/val_base_qwen25-7b.jsonl"),
    (VAL_PATH, "pred/val_cot_qwen25-7b.jsonl"),
    (VAL_PATH, "pred/val_base_llama-3.1-8b.jsonl"),
    (VAL_PATH, "pred/val_cot_llama-3.1-8b.jsonl"),
    (VAL_PATH, "pred/val_base_gemma-2-9b.jsonl"),
    (VAL_PATH, "pred/val_cot_gemma-2-9b.jsonl"),
]

print("Starting evaluation...\n")

for gold, pred in tasks:
    if os.path.exists(pred):
        print(f"\nEvaluating: {pred}")
        # Gọi file evaluate.py
        subprocess.run(["python", "evaluate.py", "-g", gold, "-p", pred])
    else:
        print(f"\nFile not found: {pred}")

print("\nEvaluation completed!")
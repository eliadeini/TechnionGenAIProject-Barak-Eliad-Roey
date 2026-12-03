"""Fine-tunes the Exit Advisor with LoRA on the CPU (no GPU, no hosted service, no cost).

Run:  python -m app.fine_tuning.fine_tune            train on all the train rows and save the adapter
      python -m app.fine_tuning.fine_tune cv         choose the number of epochs (cross-validation on train only)
      python -m app.fine_tuning.fine_tune cv 2       run one fold only
"""
import json
import os
import subprocess
import sys
import time

import torch
from peft import LoraConfig, get_peft_model
from sklearn.model_selection import GroupKFold
from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainerCallback,
                          TrainingArguments)
from transformers.utils import logging

from app.consts import BASE_MODEL_ID, BASE_MODEL_REVISION, EXIT_ADAPTER_DIR, PROCESSED_DIR, ROOT
from app.exit_advisor.exit_advisor import predict
from app.fine_tuning.build_dataset import read_jsonl

logging.set_verbosity_error()
torch.set_num_threads(8)   # leave free cores so the computer stays usable

EPOCHS = 3
BATCH_SIZE = 1
ACCUMULATION_STEPS = 4   # weights are updated every 4 rows; a real batch of 4 peaks at 12.7 GB of memory, this at 6.7 GB
LEARNING_RATE = 2e-4
CV_FILE = PROCESSED_DIR / "cv_results.json"


def tokenize(tokenizer, row):
    """Only the answer is trained: the prompt tokens get the label -100."""
    prompt = tokenizer.apply_chat_template(row["messages"][:-1], tokenize=False, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(row["messages"], tokenize=False)

    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full, add_special_tokens=False)["input_ids"]
    assert full_ids[:len(prompt_ids)] == prompt_ids

    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    return {"input_ids": full_ids, "attention_mask": [1] * len(full_ids), "labels": labels}


def accuracy(model, tokenizer, rows):
    hits = [predict(model, tokenizer, r["messages"][1]["content"]) == r["messages"][2]["content"] for r in rows]
    return sum(hits) / len(hits)


class EpochAccuracy(TrainerCallback):
    """Train and validation accuracy after every epoch, to see where overfitting starts."""

    def __init__(self, tokenizer, train_rows, valid_rows):
        self.tokenizer, self.train_rows, self.valid_rows = tokenizer, train_rows, valid_rows
        self.history = []

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        model.eval()
        record = {"epoch": round(state.epoch),
                  "train_acc": accuracy(model, self.tokenizer, self.train_rows),
                  "valid_acc": accuracy(model, self.tokenizer, self.valid_rows)}
        self.history.append(record)
        print(record, flush=True)
        model.train()


def train(rows, epochs=EPOCHS, callback=None):
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, revision=BASE_MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, revision=BASE_MODEL_REVISION, dtype=torch.float32)

    model = get_peft_model(model, LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    ))
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir=str(ROOT / "models" / "training_checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=ACCUMULATION_STEPS,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="linear",
        warmup_steps=5,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        use_cpu=True,
        seed=42,
        dataloader_pin_memory=False,
        disable_tqdm=True,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=[tokenize(tokenizer, r) for r in rows],
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100),
    )

    if callback:
        callback.tokenizer = tokenizer
        trainer.add_callback(callback)

    start = time.time()
    trainer.train()
    print(f"{(time.time() - start) / 60:.1f} minutes", flush=True)
    return model, tokenizer, trainer.state.log_history


def fine_tune():
    rows = read_jsonl(PROCESSED_DIR / "exit_train.jsonl")
    model, tokenizer, log = train(rows)

    model.save_pretrained(str(EXIT_ADAPTER_DIR))   # the LoRA matrices only, small enough for Git
    (PROCESSED_DIR / "training_log.json").write_text(json.dumps([h for h in log if "loss" in h]), encoding="utf-8")
    print("saved:", sorted(os.listdir(EXIT_ADAPTER_DIR)), flush=True)


def cross_validate_fold(fold, max_epochs=3, folds=4):
    """One fold of group K-fold on the train conversations. Validation holds original rows only."""
    rows = read_jsonl(PROCESSED_DIR / "exit_train.jsonl")
    original = [r for r in rows if r["conversation_id"] is not None]
    synthetic = [r for r in rows if r["conversation_id"] is None]
    groups = [r["conversation_id"] for r in original]

    tr, va = list(GroupKFold(n_splits=folds).split(original, groups=groups))[fold - 1]
    tr_rows, va_rows = [original[i] for i in tr], [original[i] for i in va]
    print(f"fold {fold}: {len(tr_rows) + len(synthetic)} train rows, {len(va_rows)} validation rows", flush=True)

    callback = EpochAccuracy(None, tr_rows, va_rows)
    train(tr_rows + synthetic, epochs=max_epochs, callback=callback)

    results = json.loads(CV_FILE.read_text(encoding="utf-8")) if CV_FILE.exists() else []
    results = [r for r in results if r["fold"] != fold]
    results += [{"fold": fold, "n_valid": len(va_rows), **h} for h in callback.history]
    CV_FILE.write_text(json.dumps(results), encoding="utf-8")


def cross_validate(max_epochs=3, folds=4):
    """Every fold runs in its own process, so its memory is released before the next one starts."""
    CV_FILE.unlink(missing_ok=True)
    for fold in range(1, folds + 1):
        subprocess.run([sys.executable, "-u", "-m", "app.fine_tuning.fine_tune", "cv", str(fold)],
                       cwd=ROOT, check=True, timeout=3600)

    results = json.loads(CV_FILE.read_text(encoding="utf-8"))
    for epoch in range(1, max_epochs + 1):
        part = [r for r in results if r["epoch"] == epoch]
        n = sum(r["n_valid"] for r in part)
        print(f"epoch {epoch}: mean CV accuracy {sum(r['valid_acc'] * r['n_valid'] for r in part) / n:.3f}", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] != ["cv"]:
        fine_tune()
    elif len(sys.argv) > 2:
        cross_validate_fold(int(sys.argv[2]))
    else:
        cross_validate()

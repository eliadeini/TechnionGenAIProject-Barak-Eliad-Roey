"""Fine-tunes the Exit Advisor as in the Model Optimization lesson (Part B): SFT with TRL's SFTTrainer and LoRA (PEFT),
on the CPU, then the same eval on the base model and on the fine-tuned model. Run from the project root:
    python -m app.fine_tuning.fine_tune          train, save the adapter to models/exit_advisor_lora, run the eval
    python -m app.fine_tuning.fine_tune eval     the eval only
exit_train.jsonl  {"messages": [system, user, assistant]}: 24 decision points of 8 conversations of
                  sms_conversations.json + 98 synthetic rows; the system message is the advisor's INSTRUCTIONS.
exit_test.jsonl   {"item": {...}}: 20 decision points of the 7 other conversations, never used in training."""
import gc
import json
import sys
import time
from pathlib import Path

from app.exit_advisor.exit_advisor import (BASE_MODEL_ID, BASE_MODEL_REVISION, EXIT_ADAPTER_DIR, LABELS,
                                           load_pipeline, predict)

HERE = Path(__file__).resolve().parent
TRAIN_FILE = HERE / "exit_train.jsonl"
TEST_FILE = HERE / "exit_test.jsonl"
# the trainer's output_dir and the confusion matrix images, outside the repository
OUTPUT_DIR = Path.home() / ".cache" / "recruiting-chatbot" / "exit_training"

EPOCHS = 10          # the lesson's choice for a small dataset: we want the model to learn our labels
BATCH_SIZE = 4       # 31 steps per epoch, 310 in all (measured on an i7 CPU: 68 minutes, up to 4.2 GB)
LEARNING_RATE = 2e-4


def train():
    from datasets import load_dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    # TRL recognizes the `messages` column and applies the model's chat template
    train_data = load_dataset("json", data_files=str(TRAIN_FILE), split="train")
    print(train_data, flush=True)
    peft_config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
    training_args = SFTConfig(
        output_dir=str(OUTPUT_DIR),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        logging_steps=10,
        report_to="none",
        use_cpu=True,
        bf16=False,
        save_strategy="no",   # only the final adapter is kept
        seed=42,
        model_init_kwargs={"revision": BASE_MODEL_REVISION},   # the same base model the advisor and the eval load
    )
    trainer = SFTTrainer(model=BASE_MODEL_ID, args=training_args, train_dataset=train_data, peft_config=peft_config)
    trainer.model.print_trainable_parameters()

    start = time.time()
    trainer.train()
    print(f"training: {(time.time() - start) / 60:.1f} minutes", flush=True)
    # only the adapter (the LoRA matrices), not the whole model; load_pipeline merges it into the base model
    trainer.model.save_pretrained(str(EXIT_ADAPTER_DIR))
    losses = [(round(h["epoch"], 1), round(h["loss"], 3)) for h in trainer.state.log_history if "loss" in h]
    print("loss (epoch, loss):", losses, flush=True)


def load_test_data():
    with open(TEST_FILE, encoding="utf-8") as f:
        return [json.loads(line)["item"] for line in f if line.strip()]


def run_eval(pipe, test_data):
    """The same test file and grader for both models; predict() takes End / Stay out of the model's answer"""
    y_true = [item["correct_label"] for item in test_data]
    y_pred = [predict(pipe, item["conversation_text"]) for item in test_data]
    return y_true, y_pred


def report(name, test_data, y_true, y_pred):
    """accuracy_score, the confusion matrix (printed, and saved as a heatmap) and the mistakes of one model"""
    import matplotlib
    matplotlib.use("Agg")   # image files, no window
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns
    from sklearn.metrics import accuracy_score, confusion_matrix

    accuracy = accuracy_score(y_true, y_pred)
    print(f"\n===== {name} =====")
    print("accuracy_score")
    print(accuracy)

    labels = sorted(set(y_true) | set(y_pred) | set(LABELS))   # an answer that is neither End nor Stay gets its own row
    df_cm = pd.DataFrame(confusion_matrix(y_true, y_pred, labels=labels), index=labels, columns=labels)
    print("Confusion Matrix:\n")
    print(df_cm)

    plt.figure(figsize=(6, 4))
    sns.heatmap(df_cm, annot=True, fmt="d", cmap="Blues")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.title(f"Confusion Matrix - {name}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_DIR / f"confusion_matrix_{name.replace(' ', '_')}.png", bbox_inches="tight")
    plt.close()

    print("\nmistakes:")
    for item, pred in zip(test_data, y_pred):
        if pred != item["correct_label"]:
            last = item["conversation_text"].rsplit("Candidate: ", 1)[-1]
            print(f'X  predicted: {pred:5} | correct: {item["correct_label"]:5} | conversation {item["conversation_id"]}, '
                  f'turn {item["turn_id"]}: {last}')
    return accuracy


def evaluate():
    test_data = load_test_data()
    print(len(test_data), "test rows", flush=True)
    results = {}
    for name, adapter_dir in (("base model", None), ("fine-tuned model", EXIT_ADAPTER_DIR)):
        pipe = load_pipeline(adapter_dir)
        results[name] = report(name, test_data, *run_eval(pipe, test_data))
        del pipe   # one model in memory at a time
        gc.collect()
    print(f"\nbase model {results['base model']:.0%} -> fine-tuned model {results['fine-tuned model']:.0%}", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] != ["eval"]:
        train()
    evaluate()

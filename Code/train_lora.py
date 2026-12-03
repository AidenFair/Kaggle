"""LoRA fine-tune Qwen3-8B-Base as an 18-way LLM authorship classifier."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Data" / "train.csv"
MODEL = ROOT / "Model" / "Qwen3-8B-Base"
OUT = ROOT / "Model" / "qwen3-8b-lora-clf"

MAX_LEN = 512
EPOCHS = 3
LR = 2e-4
BATCH = 1
GRAD_ACCUM = 8
LORA_R = 16
LORA_ALPHA = 32
SEED = 42
FOLD = 0  # which GroupKFold split to train; set -1 to train on all data


class TextClfDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.texts = list(texts)
        self.labels = list(labels)
        self.tok = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        enc = self.tok(
            self.texts[i],
            truncation=True,
            max_length=MAX_LEN,
            padding=False,
            return_tensors=None,
        )
        enc["labels"] = int(self.labels[i])
        return enc


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"balanced_accuracy": balanced_accuracy_score(labels, preds)}


def main():
    df = pd.read_csv(DATA)
    labels = sorted(df["model"].unique())
    label2id = {m: i for i, m in enumerate(labels)}
    id2label = {i: m for m, i in label2id.items()}
    y = df["model"].map(label2id).to_numpy()

    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    if FOLD < 0:
        train_idx = np.arange(len(df))
        val_idx = train_idx
    else:
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        splits = list(cv.split(df, y, groups=df["prompt_id"]))
        train_idx, val_idx = splits[FOLD]

    train_ds = TextClfDataset(df.iloc[train_idx]["text"], y[train_idx], tok)
    val_ds = TextClfDataset(df.iloc[val_idx]["text"], y[val_idx], tok)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.pad_token_id = tok.pad_token_id
    model.config.problem_type = "single_label_classification"

    peft_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        modules_to_save=["score"],
    )
    model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir=str(OUT / "runs"),
        num_train_epochs=EPOCHS,
        learning_rate=LR,
        per_device_train_batch_size=BATCH,
        per_device_eval_batch_size=BATCH,
        gradient_accumulation_steps=GRAD_ACCUM,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="balanced_accuracy",
        greater_is_better=True,
        logging_steps=20,
        bf16=True,
        report_to="none",
        remove_unused_columns=False,
        seed=SEED,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tok,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    print(trainer.evaluate())

    OUT.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(OUT))
    tok.save_pretrained(str(OUT))
    pd.Series(labels).to_csv(OUT / "labels.txt", index=False, header=False)
    print(f"saved -> {OUT}")


if __name__ == "__main__":
    main()

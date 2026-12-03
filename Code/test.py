"""Inference with the LoRA classifier on test.csv. No labels → no accuracy."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from torch.utils.data import Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT / "Data" / "test.csv"
BASE = ROOT / "Model" / "Qwen3-8B-Base"
ADAPTER = ROOT / "Model" / "qwen3-8b-lora-clf"
SUBMISSION = ROOT / "Data" / "submission.parquet"

MAX_LEN = 512
BATCH = 1


class TextDataset(Dataset):
    def __init__(self, texts, tokenizer):
        self.texts = list(texts)
        self.tok = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        return self.tok(
            self.texts[i],
            truncation=True,
            max_length=MAX_LEN,
            padding=False,
            return_tensors=None,
        )


def main():
    df = pd.read_csv(TEST)
    labels = Path(ADAPTER / "labels.txt").read_text().strip().splitlines()
    label2id = {m: i for i, m in enumerate(labels)}
    id2label = {i: m for i, m in enumerate(labels)}

    tok = AutoTokenizer.from_pretrained(ADAPTER, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    base = AutoModelForSequenceClassification.from_pretrained(
        BASE,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    base.config.pad_token_id = tok.pad_token_id
    model = PeftModel.from_pretrained(base, ADAPTER)
    model.eval()

    ds = TextDataset(df["text"], tok)
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(ADAPTER / "infer"),
            per_device_eval_batch_size=BATCH,
            bf16=True,
            report_to="none",
            remove_unused_columns=False,
        ),
        processing_class=tok,
    )
    pred = trainer.predict(ds)
    ids = np.argmax(pred.predictions, axis=-1)
    models = [id2label[i] for i in ids]

    out = pd.DataFrame({"id": df["id"], "model": models})
    out.to_parquet(SUBMISSION, index=False)
    print(out)
    print(out["model"].value_counts())
    print(f"saved -> {SUBMISSION}")


if __name__ == "__main__":
    main()

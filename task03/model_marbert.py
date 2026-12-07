# Task 3 - MARBERT model for Arabic sarcasm detection
# labels: 0 = not sarcastic, 1 = sarcastic

import json
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, BertForSequenceClassification

# the settings come from config_model.json so they are written in one place only
here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "config_model.json"), encoding="utf-8") as f:
    config = json.load(f)

MODEL_NAME = config["model_name"]
NUM_LABELS = config["num_labels"]
MAX_LENGTH = config["max_length"]


def get_device():
    # use the GPU when there is one, otherwise the CPU
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_tokenizer(path_or_name=MODEL_NAME):
    # path_or_name can be the hub name or a folder we saved before
    return AutoTokenizer.from_pretrained(path_or_name)


def load_model(path_or_name=MODEL_NAME, device=None):
    # MARBERT plus one linear layer on top that gives 2 scores (one per class)
    device = device or get_device()
    id2label = {int(k): v for k, v in config["label_map"].items()}
    label2id = {v: k for k, v in id2label.items()}
    model = BertForSequenceClassification.from_pretrained(
        path_or_name, num_labels=NUM_LABELS, id2label=id2label, label2id=label2id
    )
    return model.to(device)


def load_model_and_tokenizer(path_or_name=MODEL_NAME, device=None):
    # shortcut so Task 4 can get both in one line
    return load_model(path_or_name, device), load_tokenizer(path_or_name)


class NpzDataset(Dataset):
    # reads the token arrays that Task 1 saved (train_tokens.npz and so on)
    def __init__(self, npz_path):
        data = np.load(npz_path)
        self.data = {k: torch.as_tensor(data[k], dtype=torch.long) for k in data.files}

    def __len__(self):
        return len(self.data["input_ids"])

    def __getitem__(self, i):
        return {k: v[i] for k, v in self.data.items()}


class SarcasmDataset(Dataset):
    # takes raw text and tokenizes it one row at a time, labels are optional
    def __init__(self, texts, labels=None, tokenizer=None):
        self.texts = list(texts)
        self.labels = None if labels is None else [int(x) for x in labels]
        self.tokenizer = tokenizer or load_tokenizer()

    @classmethod
    def from_csv(cls, path, tokenizer=None, text_col="TEXT", label_col="LABEL"):
        df = pd.read_csv(path)
        labels = df[label_col] if label_col in df.columns else None
        return cls(df[text_col].astype(str), labels, tokenizer)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        enc = self.tokenizer(self.texts[i], truncation=True, padding="max_length",
                             max_length=MAX_LENGTH, return_tensors="pt")
        item = {k: v.squeeze(0) for k, v in enc.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[i])
        return item


def make_dataloader(dataset, batch_size=32, shuffle=False):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def save_model(model, tokenizer, out_dir):
    # saves the model, the tokenizer and our config in the same folder
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    with open(os.path.join(out_dir, "config_model.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)


def load_saved_model(out_dir, device=None):
    # loads a folder made by save_model (Task 4's checkpoint works the same way)
    return load_model_and_tokenizer(out_dir, device)


@torch.no_grad()
def predict_proba(model, tokenizer, texts, batch_size=32, device=None):
    # returns softmax probabilities with shape (n, 2), column 1 = chance of sarcasm
    device = device or next(model.parameters()).device
    model.eval()
    loader = make_dataloader(SarcasmDataset(texts, tokenizer=tokenizer), batch_size)
    out = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out.append(torch.softmax(model(**batch).logits, dim=-1).cpu())
    return torch.cat(out)

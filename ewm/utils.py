"""Split checks and experiment utilities shared by EWM tasks."""

import json
import random
import re
from pathlib import Path

import numpy as np
import torch

SPLITS = json.loads(Path(__file__).with_name("splits.json").read_text())


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def amp(device):
    return torch.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    )


def check_split_sizes(name, rows):
    counts = {k: len(v) for k, v in rows.items()}
    if counts != SPLITS[name]["counts"]:
        raise ValueError(f"Unexpected split counts for {name}")


def load_weights(model, path):
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model.eval()


def save_metrics(folder, label, seed, metrics):
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / f"{label}_{seed}.json"
    record = dict(task=label, seed=seed, metrics=metrics)
    file.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(file, metrics, flush=True)


def response_indicators(text):
    words = len(text.split())
    numbers = len(re.findall(r"\d+(?:\.\d+)?", text))
    return [
        float(bool(re.search(r"\b(don.t know|not sure|confus\w*|unsure)\b", text.lower()))),
        words / (words + 20),
        numbers / (numbers + 3),
        float("?" in text),
    ]

"""Align the student TSV with speaker-tagged past turns from TalkMoves."""

import csv
import html
import io
import re
from zipfile import ZipFile

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from .core import WorldAction
from .utils import check_split_sizes, response_indicators


def read_transcript(workbook, records):
    """Read only speaker (C), utterance (D) and transcript ID (G) in sheet one."""
    with ZipFile(io.BytesIO(workbook)) as book:
        strings = [
            html.unescape(x)
            for x in re.findall(
                "<si><t[^>]*>(.*?)</t></si>",
                book.read("xl/sharedStrings.xml").decode(),
                re.S,
            )
        ]
        raw = book.read("xl/worksheets/sheet1.xml").decode()
    rows = []
    history = []
    transcript = None
    previous = ""
    for row in re.findall("<row .*?>(.*?)</row>", raw, re.S)[1:]:
        cells = {
            k: strings[int(i)] if 't="s"' in attr else i
            for k, attr, i in re.findall(r'<c r="([CDG])\d+"([^>]*)><v>(\d+)</v></c>', row)
        }
        if "G" not in cells or "C" not in cells:
            continue
        if cells["G"] != transcript:
            history = []
            transcript = cells["G"]
        role = cells["C"]
        text = cells.get("D", "")
        if text == "nan":
            text = ""
        if role == "S":
            j = len(rows)
            if (
                j >= len(records)
                or records[j]["text_b"] != text
                or records[j]["text_a"] != previous
            ):
                raise ValueError(f"TSV and transcript disagree at student row {j}")
            rows.append(history[-7:])
        history.append((role, text))
        previous = text
    if len(rows) != len(records):
        raise ValueError("TSV and workbook student counts differ")
    return rows


def load_rows(root):
    source = {}
    with ZipFile(root / "raw/talkmoves.zip") as z:
        prefix = next(
            n.removesuffix("train_student.tsv")
            for n in z.namelist()
            if n.endswith("/data/train_student.tsv")
        )
        for part, n in [("train", 504), ("test", 63)]:
            raw = z.read(f"{prefix}{part}_student.tsv").decode()
            records = list(csv.DictReader(io.StringIO(raw), delimiter="\t"))
            history = read_transcript(z.read(f"{prefix}{part}_data_{n}.xlsx"), records)
            source[part] = [
                dict(
                    id=f"{part}:student:{i}",
                    context=r["text_a"],
                    student=r["text_b"],
                    reference="",
                    past=history[i],
                    exposure=r["text_a"],
                    label=int(float(r["labels"])),
                )
                for i, r in enumerate(records)
                if r["labels"]
            ]
    train = source["train"]
    tr, va = train_test_split(
        np.arange(len(train)),
        test_size=0.1,
        random_state=2026,
        stratify=[r["label"] for r in train],
    )
    rows = {
        "train": [train[i] for i in tr],
        "valid": [train[i] for i in va],
        "test-official": source["test"],
    }
    check_split_sizes("talkmoves", rows)
    return rows


def with_history(rows, depth):
    if depth == 1:
        return rows
    # Keep the TSV exposure for the independent forecast branch.
    return [
        dict(
            r,
            context=" ".join(
                ("Teacher: " if role == "T" else "Student: ") + x
                for role, x in r["past"][-depth:]
            )[-400:],
        )
        for r in rows
    ]


def indicator_features(rows):
    result = []
    for row in rows:
        words = set(re.findall(r"\w+", row["student"].lower()))
        ctx = set(re.findall(r"\w+", row["context"].lower()))
        nums = set(re.findall(r"\d+(?:\.\d+)?", row["student"]))
        # Two reference-overlap slots are zero because this task has no reference.
        result.append(
            [
                np.log1p(len(row["student"])) / 8,
                0.0,
                0.0,
                len(words & ctx) / max(len(words), 1),
                float(not words),
                float("?" in row["student"]),
                float(bool(nums)),
                float(bool(words & {"not", "no", "never", "cannot"})),
                np.log1p(len(words)) / 5,
                len(nums) / max(len(words), 1),
            ]
        )
    return np.asarray(result, np.float32)


def encode(rows, tokenizer, device, depth=1, paired=True):
    rows = with_history(rows, depth)

    def tokens(*texts):
        return tokenizer(
            *texts,
            padding="max_length",
            truncation=True,
            max_length=128,
            return_tensors="pt",
        )

    if paired:
        current = tokens([r["context"] for r in rows], [r["student"] for r in rows])
    else:
        current = tokens(
            [
                f"question/context: {r['context']} [SEP] reference:  [SEP] student: {r['student']}"
                for r in rows
            ]
        )
    action = tokens([r["exposure"][-1600:] for r in rows])
    data = [
        current.input_ids,
        current.attention_mask,
        action.input_ids,
        action.attention_mask,
        torch.full((len(rows), 4), torch.nan),
        torch.tensor([response_indicators(r["student"]) for r in rows], dtype=torch.float32),
        torch.tensor([[bool(r["student"].strip())] * 4 for r in rows]),
        torch.full((len(rows),), int(WorldAction.UNKNOWN), dtype=torch.long),
        torch.tensor([r["label"] for r in rows]),
        torch.from_numpy(indicator_features(rows)),
    ]
    return [v.to(device) for v in data]


def batches(t, shuffle):
    lengths = torch.stack([t[j].sum(1) for j in (1, 3)], 1).cpu().numpy()
    order = np.argsort(lengths[:, 0] + (np.random.random(len(lengths)) * 12 if shuffle else 0))
    groups = [order[i : i + 96] for i in range(0, len(order), 96)]
    if shuffle:
        np.random.shuffle(groups)
    for group in groups:
        ids = torch.as_tensor(group, device=t[0].device)
        left, right = (lengths[group].max(0) + 7) // 8 * 8
        yield (
            ids,
            [
                v[ids, :left] if j < 2 else v[ids, :right] if j < 4 else v[ids]
                for j, v in enumerate(t)
            ],
        )

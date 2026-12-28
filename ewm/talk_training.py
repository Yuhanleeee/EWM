"""Fit the EWM teachers, single-turn initializations and history models."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModel, AutoTokenizer

from .core import evolution_loss
from .talk_data import batches, encode
from .talkmoves import ARCHITECTURES, ReplyModel, WorldDialogue, metrics, predict
from .utils import amp, load_weights, seed_all


class MeasurementTeacher(nn.Module):
    """The EWM measurement component used to construct soft training targets."""

    def __init__(self, path):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(path, local_files_only=True)
        self.indicator = nn.Sequential(nn.Linear(10, 32), nn.Tanh())
        self.head = nn.Sequential(
            nn.Linear(self.encoder.config.hidden_size + 32, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 5),
        )

    def forward(self, b):
        h = self.encoder(input_ids=b[0], attention_mask=b[1]).last_hidden_state[:, 0]
        return self.head(torch.cat((h, self.indicator(b[9])), -1)), None


def auxiliary(model, b):
    loss, _ = evolution_loss(model.trace, b[4], b[5], b[6])
    return loss


def select(model, score, best, epoch, file):
    if not np.isfinite(score):
        raise FloatingPointError("Non-finite validation score")
    print(file.name, epoch, "validation score", score, flush=True)
    if score > best:
        torch.save(model.state_dict(), file)
    return max(score, best)


def fit_teacher(model, train, valid, file):
    """Train the measurement or transition teacher using fixed-length batches."""
    transition = isinstance(model, WorldDialogue)
    groups = (
        [
            {"params": model.encoder.parameters(), "lr": 2e-5},
            {"params": model.world.parameters(), "lr": 0.001},
        ]
        if transition
        else model.parameters()
    )
    opt = torch.optim.Adam(groups, lr=2e-5)
    tr = DataLoader(TensorDataset(*train), batch_size=32, shuffle=True)
    va = DataLoader(TensorDataset(*valid), batch_size=8 if transition else 64)
    best = -1
    device = train[0].device
    y = valid[8].cpu().numpy()
    for epoch in range(1, 4):
        model.train()
        for b in tr:
            opt.zero_grad(set_to_none=True)
            with amp(device):
                loss = F.cross_entropy(model(b)[0], b[8])
                if transition:
                    loss = loss + 0.2 * auxiliary(model, b)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            opt.step()
        model.eval()
        with torch.no_grad():
            pred = []
            for b in va:
                with amp(device):
                    z = model(b)[0]
                pred.append(z.float().softmax(-1).argmax(-1))
            p = torch.cat(pred).cpu().numpy()
        score = metrics(y, p, np.zeros_like(y))["macro_f1"]
        best = select(model, score, best, epoch, file)


def microbatches(stage, seed, b):
    # Preserve the original optimizer steps and memory-dependent splitting.
    if stage == "rob":
        return 2 if seed != 17 and max(b[0].size(1), b[2].size(1)) >= 72 else 1
    return 2 if stage == "rob5" and b[0].size(1) >= 96 else 1


def fit_reply(model, stage, seed, train, valid, lengths, file, soft=None):
    """Train an EWM residual head, with distillation only at the focus stage."""
    epochs, lr = {
        "skip": (5, 4e-5),
        "focus": (4, 3.5e-5),
        "rob": (3, 2e-5),
        "dist3": (2, 2e-5),
        "dist7": (2, 2e-5),
        "rob5": (2, 1e-5),
    }[stage]
    device = train[0].device
    opt = torch.optim.AdamW(
        [
            dict(params=model.encoder.parameters(), lr=lr),
            dict(params=model.world.parameters(), lr=0.001),
            dict(params=model.res.parameters(), lr=0.0005),
        ],
        fused=device.type == "cuda",
        weight_decay=0.01,
    )
    steps = epochs * ((len(train[0]) + 95) // 96)
    floor = 0.04 if stage == "skip" else 0.03
    schedule = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: max(floor, min(i / (0.08 * steps), (steps - i) / (0.92 * steps)))
    )
    weight = None
    if stage == "skip":
        weight = torch.bincount(train[8], minlength=5).float().clamp_min(1) ** (-0.23)
        weight /= weight.mean()
    if (stage == "focus") != (soft is not None):
        raise ValueError("Only the focus stage requires teacher targets")
    y = valid[8].cpu().numpy()
    best = -1
    ce = F.cross_entropy
    for epoch in range(1, epochs + 1):
        model.train()
        for ix, batch in batches(train, True):
            opt.zero_grad(set_to_none=True)
            parts = microbatches(stage, seed, batch)
            for b in zip(*(v.chunk(parts) for v in batch), strict=True):
                with amp(device):
                    z, h = model(b)
                    aux = auxiliary(model, b)
                    if stage == "skip":
                        loss = (
                            ce(z, b[8], weight=weight)
                            + 0.2 * aux
                            + 0.15 * ce(h, b[8], weight=weight)
                        )
                    elif stage == "focus":
                        loss = (
                            0.35 * ce(z, b[8])
                            + 2.6 * ce(z / 2, soft[ix])
                            + 0.2 * aux
                            + 0.1 * ce(h, b[8])
                        )
                    else:
                        loss = ce(z, b[8]) + 0.2 * aux + 0.1 * ce(h, b[8])
                (loss / parts).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            schedule.step()
        pred = predict(model, valid).argmax(1).cpu().numpy()
        values = metrics(y, pred, lengths)
        score = values["macro_f1"]
        if stage not in ("skip", "focus"):
            score = np.mean(list(values.values())) + 0.4 * score
        best = select(model, score, best, epoch, file)


def train(args, rows):
    """All teachers see training data only. Validation selects each checkpoint."""
    device = args.device
    lengths = np.array([len(r["student"].split()) for r in rows["valid"]])

    def path(tag, seed):
        return args.checkpoints / f"{tag}_{seed}.pt"

    def inputs(tok, depth=1, paired=True):
        return tuple(encode(rows[k], tok, device, depth, paired) for k in ("train", "valid"))

    dist = args.data / "models/distilbert"
    tok = AutoTokenizer.from_pretrained(dist, local_files_only=True)
    source = inputs(tok, paired=False)
    pair = inputs(tok)
    for seed in args.seeds:
        teachers = []
        for name, cls in [
            ("measurement", MeasurementTeacher),
            ("transition", WorldDialogue),
        ]:
            seed_all(seed)
            model = cls(dist).to(device)
            file = path(name, seed)
            fit_teacher(model, *source, file)
            load_weights(model, file)
            teachers.append((predict(model, source[0]) / 2).softmax(-1))
            del model
        seed_all(seed)
        model = ReplyModel(dist, tok.sep_token_id, stage="skip").to(device)
        fit_reply(model, "skip", seed, *pair, lengths, path("skip", seed))
        load_weights(model, path("skip", seed))
        teachers.append((predict(model, pair[0]) / 2).softmax(-1))
        del model
        soft = torch.stack(teachers).mean(0)
        seed_all(seed)
        model = ReplyModel(dist, tok.sep_token_id, stage="focus").to(device)
        fit_reply(model, "focus", seed, *pair, lengths, path("focus", seed), soft)
        del model, soft, teachers
    del source, pair
    rob = args.data / "models/roberta-base"
    tok = AutoTokenizer.from_pretrained(rob, local_files_only=True)
    pair = inputs(tok)
    for seed in args.seeds:
        seed_all(seed)
        model = ReplyModel(rob, tok.sep_token_id).to(device)
        fit_reply(model, "rob", seed, *pair, lengths, path("rob", seed))
        del model
    del pair
    for name, (encoder, depth) in ARCHITECTURES.items():
        backbone = args.data / "models" / encoder
        tok = AutoTokenizer.from_pretrained(backbone, local_files_only=True)
        pair = inputs(tok, depth)
        for seed in args.seeds:
            seed_all(seed)
            model = ReplyModel(backbone, tok.sep_token_id).to(device)
            load_weights(model, path("rob" if name == "rob5" else "focus", seed))
            fit_reply(model, name, seed, *pair, lengths, path(name, seed))
            del model
        del pair

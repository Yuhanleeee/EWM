"""TalkMoves EWM with prior turns, a within-seed ensemble of three world models."""

import numpy as np
import torch
from scipy.special import softmax
from torch import nn
from transformers import AutoModel, AutoTokenizer

from .core import LocalEducationWorld, WorldAction
from .talk_data import batches, encode, load_rows
from .utils import amp, load_weights, save_metrics

ARCHITECTURES = {
    "dist3": ("distilbert", 3),
    "dist7": ("distilbert", 7),
    "rob5": ("roberta-base", 5),
}


class WorldDialogue(nn.Module):
    def __init__(self, path):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(path, local_files_only=True)
        self.encoder.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        self.world = LocalEducationWorld(
            (
                "C:uncertainty_expression_proxy",
                "C:own_response_length_proxy",
                "C:own_numeric_expression_proxy",
                "C:own_question_expression_proxy",
            ),
            4,
            self.encoder.config.hidden_size,
            outcomes=5,
            supported_actions=(WorldAction.UNKNOWN, WorldAction.MEASURE_RESPONSE),
        )

    def forecast(self, action_ids, action_mask, before_values, kind):
        hidden = self.encoder(
            input_ids=action_ids, attention_mask=action_mask
        ).last_hidden_state[:, 0]
        prior = self.world.initial(torch.nan_to_num(before_values, nan=0.5))
        before = self.world.observe(prior, before_values)
        return self.world.advance(before, kind, hidden)

    def forward(self, b):
        ids, mask, action_ids, action_mask, before, after, observed, kind = b[:8]
        self.trace = self.forecast(action_ids, action_mask, before, kind)
        tokens = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        measured = self.world.advance(
            self.trace.after, WorldAction.MEASURE_RESPONSE, tokens[:, 0]
        )
        posterior = self.world.observe(measured.after, after, observed)
        logits = self.world.readout(posterior)
        return logits, tokens


class ReplyModel(WorldDialogue):
    def __init__(self, path, sep, stage="history"):
        super().__init__(path)
        self.encoder.gradient_checkpointing_disable()
        self.sep = sep
        self.stage = stage
        if stage in ("skip", "focus"):
            # Preserve the seed stream of the initial residual layer before widening.
            self.res = nn.Sequential(nn.Dropout(0.2), nn.Linear(778, 5))
        if stage != "skip":
            self.res = nn.Sequential(nn.Dropout(0.2), nn.Linear(1546, 5))

    def forward(self, b):
        logits, tokens = super().forward(b)
        parts = [tokens[:, 0]]
        if self.stage != "skip":
            separators = b[0].eq(self.sep)
            count = separators.cumsum(1)
            reply = (
                (count == 1 if self.stage == "focus" else count > 0)
                & ~separators
                & b[1].bool()
            )
            pooled = (tokens * reply.unsqueeze(-1)).sum(1) / reply.sum(
                1, keepdim=True
            ).clamp_min(1)
            parts.append(pooled)
        parts.append(b[9] * 3)
        return logits + self.res(torch.cat(parts, 1)), logits


@torch.no_grad()
def predict(model, data):
    model.eval()
    z = torch.zeros(len(data[0]), 5, device=data[0].device)
    with amp(data[0].device):
        for ids, b in batches(data, False):
            z[ids] = model(b)[0].float()
    return z


def metrics(y, p, lengths):
    def f1(mask):
        m = np.bincount(5 * y[mask] + p[mask], minlength=25).reshape(5, 5)
        return 2 * np.diag(m) / (m.sum(0) + m.sum(1)).clip(1)

    all_f1 = f1(lengths >= 0)
    return dict(
        accuracy=float((y == p).mean()),
        macro_f1=float(all_f1.mean()),
        weighted_f1=float(np.average(all_f1, weights=np.bincount(y, minlength=5))),
        short=float(f1((lengths > 0) & (lengths <= 3)).mean()),
        long=float(f1(lengths >= 4).mean()),
    )


def pool(logits, lengths, train_prior):
    """Fixed validation-selected weights. Empty replies use the overall adjustment."""
    a, b, c = [softmax(logits[k].astype(float), axis=-1) for k in ARCHITECTURES]
    p = (a + b + 2 * c) / 4
    factor = 0.1 - 0.15 * ((lengths > 0) & (lengths <= 3))
    return (np.log(p.clip(1.0e-8)) + np.log(train_prior) * factor[:, None]).argmax(-1)


def run(args):
    rows = load_rows(args.data)
    if args.action == "train":
        from .talk_training import train

        return train(args, rows)
    test = rows["test-official"]
    y = np.array([r["label"] for r in test])
    lengths = np.array([len(r["student"].split()) for r in test])
    freq = np.bincount([r["label"] for r in rows["train"]])
    logits = {seed: {} for seed in args.seeds}
    for arch, (encoder, depth) in ARCHITECTURES.items():
        path = args.data / "models" / encoder
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        data = encode(test, tok, args.device, depth)
        model = ReplyModel(path, tok.sep_token_id).to(args.device)
        for seed in args.seeds:
            file = args.checkpoints / f"{arch}_{seed}.pt"
            print("evaluate", file, flush=True)
            load_weights(model, file)
            logits[seed][arch] = predict(model, data).cpu().numpy()
        del data, model
    for seed in args.seeds:
        p = pool(logits[seed], lengths, freq / freq.sum())
        save_metrics(args.output, "talkmoves", seed, metrics(y, p, lengths))
        np.save(args.output / f"classes_{seed}.npy", p)

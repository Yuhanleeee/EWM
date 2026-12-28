"""QATD dialogue splits, state prefix generator and greedy evaluation."""

import io
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer

from .core import LocalEducationWorld, WorldAction, evolution_loss
from .utils import (
    amp,
    check_split_sizes,
    load_weights,
    response_indicators,
    save_metrics,
    seed_all,
)


def load_qatd(root):
    result = {}
    with ZipFile(root / "raw/qatd.zip") as z:
        metadata = pd.read_csv(
            io.BytesIO(
                z.read(
                    next(n for n in z.namelist() if n.endswith("/dq-question-metadata.csv"))
                )
            ),
            keep_default_na=False,
        )
        questions = {
            int(k): " ".join(
                f"{r.Label}: {r.Text}" for r in g.sort_values("Sequence").itertuples()
            )
            for k, g in metadata.groupby("InterventionId", sort=False)
        }
        for split in ["train", "test"]:
            name = next(
                n for n in z.namelist() if n.endswith(f"/anchored-dialogues/{split}.csv")
            )
            frame = pd.read_csv(io.BytesIO(z.read(name)), keep_default_na=False)
            rows = []
            for intervention, group in frame.groupby("InterventionId", sort=True):
                messages = []
                for r in group.sort_values("MessageSequence").itertuples():
                    role = "Tutor" if r.IsTutor else "Student"
                    text = str(r.MessageString).strip()
                    if not text:
                        continue
                    if messages and messages[-1][0] == role:
                        messages[-1] = (role, messages[-1][1] + " " + text)
                    else:
                        messages.append((role, text))
                history = []
                for t, (role, text) in enumerate(messages):
                    if role == "Tutor" and any(x[0] == "Student" for x in history):
                        rows.append(
                            {
                                "id": f"{intervention}:{t}",
                                "group": str(intervention),
                                "context": questions.get(int(intervention), ""),
                                "history": " ".join(f"{r}: {s}" for r, s in history),
                                "latest_student": history[-1][1],
                                "recent_tutor": next(
                                    (s for r, s in reversed(history[:-1]) if r == "Tutor"),
                                    "",
                                ),
                                "next_student_text": messages[t + 1][1]
                                if t + 1 < len(messages) and messages[t + 1][0] == "Student"
                                else "",
                                "target": text,
                            }
                        )
                    history.append((role, text))
            result[split] = rows
    groups = sorted({r["group"] for r in result["train"]}, key=int)
    rng = np.random.default_rng(2026)
    rng.shuffle(groups)
    valid = set(groups[: max(1, len(groups) // 10)])
    result["valid"] = [r for r in result["train"] if r["group"] in valid]
    result["train"] = [r for r in result["train"] if r["group"] not in valid]
    if {r["group"] for r in result["train"]} & {r["group"] for r in result["test"]}:
        raise ValueError("QATD intervention leakage")
    return result


def render(row, kind):
    prefix = (
        "generate tutor response: " if kind == "all" else "generate follow-up tutor question: "
    )
    # Keep the latest student message ahead of optional history on truncation.
    return (
        prefix
        + f"latest student: {row['latest_student'][-1000:]} "
        + f"recent tutor: {row['recent_tutor'][-1200:]} "
        + f"lesson question: {row['context']} prior dialogue: {row['history'][-1800:]}"
    )


def generation_metrics(references, hypotheses):
    import sacrebleu
    from rouge_score.rouge_scorer import RougeScorer

    if not references or len(references) != len(hypotheses):
        raise ValueError("Expected one prediction per reference")
    scorer = RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scores = [scorer.score(r, h) for r, h in zip(references, hypotheses, strict=True)]
    bleu = sacrebleu.metrics.BLEU()
    bleu_score = bleu.corpus_score(hypotheses, [references])
    return {
        "n": len(references),
        "bleu": float(bleu_score.score),
        "rouge1": float(np.mean([x["rouge1"].fmeasure for x in scores])),
        "rouge2": float(np.mean([x["rouge2"].fmeasure for x in scores])),
        "rougeL": float(np.mean([x["rougeL"].fmeasure for x in scores])),
        "bleu_signature": str(bleu.get_signature()),
    }


def annotations(rows):
    before = []
    after = []
    mask = []
    for row in rows:
        before.append(response_indicators(row["latest_student"]))
        target = row.get("next_student_text", "")
        after.append(response_indicators(target) if target else [0.0] * 4)
        mask.append([bool(target)] * 4)
    return (
        np.asarray(before, np.float32),
        np.asarray(after, np.float32),
        np.asarray(mask, bool),
    )


class WorldConditionalGenerator(nn.Module):
    def __init__(self, model_path):
        super().__init__()
        self.adapter_lr = 0.001
        from transformers import AutoModelForSeq2SeqLM

        self.language = AutoModelForSeq2SeqLM.from_pretrained(
            model_path, local_files_only=True
        )
        self.language.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        self.language.config.use_cache = False
        dim = self.language.config.d_model
        keys = (
            "M:expressed_uncertainty_proxy",
            "R:response_length_proxy",
            "R:numeric_expression_proxy",
            "M:question_expression_proxy",
        )
        self.world = LocalEducationWorld(
            keys, dim, dim, supported_actions=(WorldAction.TUTOR_MESSAGE,)
        )
        self.prefix = nn.Sequential(nn.Linear(len(keys) + 48, dim), nn.Tanh())

    def conditioned(self, input_ids, attention_mask, world_values):
        from transformers.modeling_outputs import BaseModelOutput

        hidden = self.language.get_encoder()(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state
        pooled = (hidden * attention_mask.unsqueeze(-1)).sum(1) / attention_mask.sum(
            1, keepdim=True
        ).clamp_min(1)
        before = self.world.observe(self.world.initial(pooled), world_values)
        action = WorldAction.TUTOR_MESSAGE
        planned = self.world.advance(before, action, pooled)
        token = (
            self.prefix(torch.cat((planned.after.mean, planned.after.memory), -1))
            .unsqueeze(1)
            .to(hidden.dtype)
        )
        encoded = BaseModelOutput(last_hidden_state=torch.cat((token, hidden), 1))
        extended = torch.cat((torch.ones_like(attention_mask[:, :1]), attention_mask), 1)
        return encoded, extended, before, planned

    def optimizer_groups(self, lr):
        return [
            {"params": self.language.parameters(), "lr": lr},
            {
                "params": list(self.world.parameters()) + list(self.prefix.parameters()),
                "lr": self.adapter_lr,
            },
        ]

    def feedback_transition(self, before, action_ids, action_mask):
        ah = self.language.get_encoder()(
            input_ids=action_ids, attention_mask=action_mask
        ).last_hidden_state
        action = (ah * action_mask.unsqueeze(-1)).sum(1) / action_mask.sum(
            1, keepdim=True
        ).clamp_min(1)
        kind = WorldAction.TUTOR_MESSAGE
        return self.world.advance(before, kind, action)

    def forward(
        self,
        input_ids,
        attention_mask,
        labels,
        world_values,
        world_after,
        world_mask,
        action_ids,
        action_mask,
    ):
        encoded, mask, before, _ = self.conditioned(input_ids, attention_mask, world_values)
        lm = self.language(encoder_outputs=encoded, attention_mask=mask, labels=labels)
        # The logged action enters only the auxiliary next-reply objective.
        trace = self.feedback_transition(before, action_ids, action_mask)
        aux, self.evolution = evolution_loss(trace, world_values, world_after, world_mask)
        self.trace = trace
        self.audit_targets = (world_values, world_after, world_mask)
        return SimpleNamespace(loss=lm.loss + 0.2 * aux, lm_loss=lm.loss, logits=lm.logits)

    @torch.no_grad()
    def generate(self, input_ids, attention_mask, world_values, **kwargs):
        encoded, mask, _, _ = self.conditioned(input_ids, attention_mask, world_values)
        return self.language.generate(
            encoder_outputs=encoded, attention_mask=mask, use_cache=True, **kwargs
        )


def dataset(rows, kind, tokenizer):
    source = tokenizer(
        [render(row, kind) for row in rows],
        truncation=True,
        padding="max_length",
        max_length=384,
        return_tensors="pt",
    )
    action = tokenizer(
        text_target=[r["target"] for r in rows],
        truncation=True,
        padding="max_length",
        max_length=96,
        return_tensors="pt",
    ).input_ids
    mask = action.ne(tokenizer.pad_token_id)
    labels = action.masked_fill(~mask, -100)
    return TensorDataset(
        source.input_ids,
        source.attention_mask,
        labels,
        *map(torch.from_numpy, annotations(rows)),
        action,
        mask.long(),
    )


@torch.no_grad()
def validation_nll(model, loader, device):
    model.eval()
    total = tokens = 0
    for batch in loader:
        with amp(device):
            out = model(*(v.to(device) for v in batch))
        n = int(batch[2].ne(-100).sum())
        total += float(out.lm_loss) * n
        tokens += n
    return total / tokens


def fit(model, train, valid, device, checkpoint):
    tr = DataLoader(train, batch_size=16, shuffle=True)
    va = DataLoader(valid, batch_size=8)
    opt = torch.optim.Adam(model.optimizer_groups(3e-4), lr=3e-4)
    best = float("inf")
    for epoch in range(1, 4):
        model.train()
        for batch in tr:
            opt.zero_grad(set_to_none=True)
            with amp(device):
                loss = model(*(v.to(device) for v in batch)).loss
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            opt.step()
        score = validation_nll(model, va, device)
        print(checkpoint.name, epoch, "validation NLL", score, flush=True)
        if score < best:
            best = score
            torch.save(model.state_dict(), checkpoint)


@torch.no_grad()
def decode(model, rows, kind, tokenizer, device):
    model.eval()
    result = []
    for start in range(0, len(rows), 16):
        batch = rows[start : start + 16]
        enc = tokenizer(
            [render(row, kind) for row in batch],
            max_length=384,
            truncation=True,
            padding=True,
            return_tensors="pt",
        ).to(device)
        values = torch.tensor(
            [response_indicators(r["latest_student"]) for r in batch], device=device
        )
        with amp(device):
            ids = model.generate(
                **enc,
                world_values=values,
                max_new_tokens=96,
                num_beams=1,
                do_sample=False,
            )
        result.extend(tokenizer.batch_decode(ids, skip_special_tokens=True))
    return result


def run(args):
    source = load_qatd(args.data)
    path = args.data / "models/t5-small"
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    for kind in ("all", "questions"):
        rows = {
            s: [r for r in items if kind == "all" or r["target"].rstrip().endswith("?")]
            for s, items in source.items()
        }
        check_split_sizes(kind, rows)
        if args.action == "train":
            tr, va = [dataset(rows[s], kind, tokenizer) for s in ("train", "valid")]
        for seed in args.seeds:
            seed_all(seed)
            file = args.checkpoints / f"{kind}_{seed}.pt"
            print(args.action, file, flush=True)
            model = WorldConditionalGenerator(path).to(args.device)
            if args.action == "train":
                fit(model, tr, va, args.device, file)
            else:
                load_weights(model, file)
                pred = decode(model, rows["test"], kind, tokenizer, args.device)
                scores = generation_metrics([r["target"] for r in rows["test"]], pred)
                save_metrics(
                    args.output,
                    kind,
                    seed,
                    {k: scores[k] for k in ("bleu", "rouge2", "rougeL")},
                )
            del model

"""Full-catalog EWM training and the extended state-memory readout."""

import hashlib
import json
from collections import Counter

import numpy as np
import torch
from scipy.sparse import csr_matrix
from torch import nn
from torch.nn import functional as F

from .core import LocalEducationWorld, WorldAction, evolution_loss
from .utils import SPLITS, load_weights, save_metrics, seed_all


def _cohort(user):
    return int(hashlib.sha256(user.encode()).hexdigest()[:16], 16) % 20 == 0


def preprocess(root, maxlen=50):
    path = root / "raw/mooccubex_user_video.json"
    users = []
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if not _cohort(row["user_id"]):
                continue
            segments = []
            for video in row.get("seq", []):
                for seg in video.get("segment", []):
                    time = seg.get("local_start_time")
                    speed = seg.get("speed", 1)
                    if time is None or speed <= 0:
                        continue
                    duration = (
                        max(
                            0,
                            float(seg.get("end_point", 0)) - float(seg.get("start_point", 0)),
                        )
                        / speed
                    )
                    segments.append((float(time), video["video_id"], duration, float(speed)))
            segments.sort(key=lambda x: x[0])
            visits = []
            for time, item, duration, speed in segments:
                if visits and item == visits[-1][1]:
                    visits[-1][2] += duration
                    visits[-1][3].append(speed)
                else:
                    visits.append([time, item, duration, [speed]])
            if len(visits) < 8:
                continue
            users.append((row["user_id"], visits))
    # Training ends four visits before the sequence end: validation + 3 test visits.
    freq = Counter(v[1] for u, visits in users for v in visits[:-4])
    catalog = sorted(k for k, n in freq.items() if n >= 2)
    mapping = {k: i + 1 for i, k in enumerate(catalog)}
    n_items = len(catalog)
    arrays = {
        k: []
        for k in [
            "train_x",
            "train_y",
            "train_f",
            "val_x",
            "val_f",
            "val_y",
            "test_x",
            "test_f",
            "test_y",
            "ids",
            "train_ids",
        ]
    }

    def encoded(visits):
        x = []
        f = []
        seen = set()
        for t, (time, item, duration, speeds) in enumerate(visits):
            x.append(mapping.get(item, 0))
            gap = 0 if t == 0 else max(0, time - visits[t - 1][0]) / 86400
            f.append(
                [
                    np.log1p(duration) / 10,
                    np.mean(speeds) / 3,
                    np.log1p(gap) / 6,
                    len(seen) / max(t, 1),
                    float(item in seen),
                    1.0,
                    1.0,
                ]
            )
            seen.add(item)
        return x, f

    def pad(x, f):
        a = np.zeros(maxlen, np.int64)
        b = np.zeros((maxlen, 7), np.float32)
        xx = x[-maxlen:]
        ff = f[-maxlen:]
        a[: len(xx)] = xx
        b[: len(ff)] = ff
        return a, b

    for user, visits in users:
        x, f = encoded(visits)
        train = x[:-4]
        trf = f[:-4]
        bos = [0, 0, 0, 0, 0, 1, 0]  # sequence-start marker, not a student observation
        # All eligible users contribute TRAINING, even if their test target is OOV.
        inputs = [0] + train[:-1]
        input_f = [bos] + trf[:-1]
        for start in range(0, len(train), maxlen):
            tx, tf = pad(inputs[start : start + maxlen], input_f[start : start + maxlen])
            ty = np.zeros(maxlen, np.int64)
            target = train[start : start + maxlen]
            ty[: len(target)] = target
            if not np.any(ty > 0):
                continue
            for key, value in [
                ("train_x", tx),
                ("train_f", tf),
                ("train_y", ty),
                ("train_ids", f"{user}:chunk{start}"),
            ]:
                arrays[key].append(value)
        if x[-4] == 0 or x[-3] == 0:
            continue
        # OOV context has an explicit absent item token; no fabricated resource ID.
        vx, vf = pad([0] + train, [bos] + trf)
        ex, ef = pad([0] + x[:-3], [bos] + f[:-3])
        for key, value in [
            ("val_x", vx),
            ("val_f", vf),
            ("val_y", x[-4]),
            ("test_x", ex),
            ("test_f", ef),
            ("test_y", x[-3]),
            ("ids", user),
        ]:
            arrays[key].append(value)
    data = {k: np.asarray(v) for k, v in arrays.items()}
    data["n_items"] = np.asarray(n_items)
    checks = dict(
        training_chunks=len(data["train_x"]),
        catalog_size=n_items,
        evaluated_users=len(data["test_y"]),
    )
    if checks != SPLITS["mooccubex"]:
        raise ValueError("Unexpected MOOCCubeX split or catalog size")
    return data


def bound(x):
    return x.clamp_min(0) / (1 + x.clamp_min(0))


class WorldRecommender(nn.Module):
    """Policy and action-conditioned viewing dynamics are separate paths.

    The next item ID is used only in the factual world loss, NEVER in ranking
    that next item.
    """

    def __init__(self, n_items, dim=64):
        super().__init__()
        self.embedding = nn.Embedding(n_items + 1, dim, padding_idx=0)
        self.history = nn.GRU(dim + 7, dim, batch_first=True)
        self.world = LocalEducationWorld(
            ("E:view_duration_proxy", "E:view_speed_proxy", "E:visit_gap_proxy"),
            dim,
            dim,
            supported_actions=(WorldAction.VISIT_RESOURCE, WorldAction.UNKNOWN),
        )
        self.policy = nn.Linear(48 + 3, dim)
        self.n_items = n_items

    def policy_state(self, b):
        return self.policy(torch.cat((b.mean, b.memory), -1))

    def forward(self, x, features):
        e = self.embedding(x)
        h, _ = self.history(torch.cat((e, features), -1))
        previous = torch.cat((torch.zeros_like(h[:, :1]), h[:, :-1]), 1)
        value = bound(features[:, :, :3])
        old = torch.cat((torch.zeros_like(value[:, :1]), value[:, :-1]), 1)
        old_mask = (
            torch.cat((torch.zeros_like(features[:, :1, 6]), features[:, :-1, 6]), 1) > 0
        )
        belief = self.world.observe(
            self.world.initial(previous.reshape(-1, previous.shape[-1])),
            old.reshape(-1, 3),
            old_mask.unsqueeze(-1).expand_as(old).reshape(-1, 3),
        )
        kinds = torch.where(
            x.reshape(-1) > 0, int(WorldAction.VISIT_RESOURCE), int(WorldAction.UNKNOWN)
        )
        self.trace = self.world.advance(belief, kinds, e.reshape(-1, e.shape[-1]))
        self.posterior = self.world.observe(
            self.trace.after,
            value.reshape(-1, 3),
            (features[:, :, 6] > 0).unsqueeze(-1).expand_as(value).reshape(-1, 3),
        )
        self.shape = x.shape
        self.features = features
        return self.policy_state(self.posterior).reshape(*x.shape, -1)


def training_loss(model, x, f, y):
    """Full next-video cross entropy plus masked factual observation loss."""
    h = model(x, f)
    mask = (y > 0) & (f[:, :, 5] > 0)
    scores = F.linear(h.reshape(-1, h.shape[-1]), model.embedding.weight[1:])
    task = F.cross_entropy(scores, (y - 1).reshape(-1), ignore_index=-1)
    target = torch.zeros_like(f[:, :, :3])
    valid = torch.zeros_like(target, dtype=torch.bool)
    target[:, :-1] = bound(f[:, 1:, :3])
    valid[:, :-1] = (f[:, 1:, 6] > 0).unsqueeze(-1)
    future = model.world.advance(
        model.posterior,
        WorldAction.VISIT_RESOURCE,
        model.embedding(y).reshape(-1, h.shape[-1]),
    )
    valid = valid & mask.unsqueeze(-1)
    aux, _ = evolution_loss(
        future,
        bound(f[:, :, :3]).reshape(-1, 3),
        target.reshape(-1, 3),
        valid.reshape(-1, 3),
        (f[:, :, 6] > 0).unsqueeze(-1).expand_as(target).reshape(-1, 3),
    )
    return task + 0.2 * aux


def rank_targets(scores, y, last=None):
    """Mask padding and optionally the just-visited video. Lower IDs win ties."""
    i = torch.arange(len(y), device=scores.device)
    if last is not None:
        if torch.any(last == y):
            raise ValueError("Adjacent visits should have been merged")
        scores[i, last] = -torch.inf
    scores[:, 0] = -torch.inf
    target = scores[i, y, None]
    ids = torch.arange(scores.size(1), device=scores.device)
    return 1 + ((scores > target) | ((scores == target) & (ids < y[:, None]))).sum(1)


def metrics(ranks):
    ranks = np.asarray(ranks, dtype=np.float64)
    if (
        ranks.ndim != 1
        or not len(ranks)
        or not np.all((ranks >= 1) & (ranks == np.floor(ranks)))
    ):
        raise ValueError("Expected one positive integer rank per user")
    out = {}
    for k in (10, 20):
        hit = ranks <= k
        out[f"recall@{k}"] = float(hit.mean())
        out[f"ndcg@{k}"] = float((hit / np.log2(1 + ranks)).mean())
        out[f"mrr@{k}"] = float((hit / ranks).mean())
    return out


@torch.no_grad()
def validation(model, valid):
    model.eval()
    ranks = []
    for x, f, y in zip(*(v.split(128) for v in valid), strict=True):
        h = model(x, f)
        last = (f[:, :, 5] > 0).sum(1) - 1
        scores = h[torch.arange(len(x), device=x.device), last] @ model.embedding.weight.T
        ranks.append(rank_targets(scores, y))
    return metrics(torch.cat(ranks).cpu().numpy())["ndcg@10"]


def fit(model, data, seed, device, checkpoint):
    def tensors(split):
        return [torch.as_tensor(data[f"{split}_{k}"], device=device) for k in ("x", "f", "y")]

    x, f, y = tensors("train")
    valid = tensors("val")
    opt = torch.optim.Adam(model.parameters(), lr=0.001, fused=device.type == "cuda")
    rng = torch.Generator(device=device).manual_seed(seed + 100)
    best = -1
    selected = 0
    for epoch in range(1, 46):
        model.train()
        for indices in torch.randperm(len(x), device=device, generator=rng).split(128):
            opt.zero_grad(set_to_none=True)
            loss = training_loss(model, x[indices], f[indices], y[indices])
            loss.backward()
            nn.utils.clip_grad_norm_(
                model.parameters(), 5.0, foreach=True, error_if_nonfinite=True
            )
            opt.step()
        score = validation(model, valid)
        print(checkpoint.name, epoch, "validation NDCG@10", score, flush=True)
        if score > best:
            best = score
            selected = epoch
            torch.save(model.state_dict(), checkpoint)
        if epoch - selected >= 4:
            break


@torch.no_grad()
def state_keys(model, data, split, device):
    """Two separately normalized vectors per position, EWM posterior and GRU."""
    x, f = [torch.as_tensor(data[f"{split}_{k}"], device=device) for k in ("x", "f")]
    result = []
    for items, features in zip(x.split(256), f.split(256), strict=True):
        model(items, features)
        state = model.posterior
        memory = torch.cat([state.mean, state.memory], 1).view(len(items), items.size(1), -1)
        context = model.history(torch.cat([model.embedding(items), features], 2))[0]
        result.append(
            torch.cat([F.normalize(memory, dim=2), F.normalize(context, dim=2)], 2)
            .cpu()
            .numpy()
        )
    return np.concatenate(result)


def counts(a, b, sources, n, device):
    """Only count training transitions with known endpoints."""
    unique, idx = np.unique(sources, return_inverse=True)
    keep = np.isin(a, unique) & (a > 0) & (b > 0)
    m = csr_matrix(
        (np.ones(keep.sum(), np.float32), (np.searchsorted(unique, a[keep]), b[keep])),
        shape=(len(unique), n),
    )
    return torch.tensor(m[idx].toarray(), device=device)


def transition_scores(a, b, x, lengths, n, device):
    """Validation-selected frequency, context and history features."""
    ix = np.arange(len(x))
    last = x[ix, lengths - 1]
    prev = np.where(lengths > 1, x[ix, lengths - 2], 0)

    def count(u, v, source):
        return counts(u, v, source, n, device)

    prior = count(a, b, last)
    pair = count(
        np.where(a[:, :-1] * a[:, 1:] > 0, a[:, :-1] * n + a[:, 1:], 0),
        b[:, 1:],
        np.where(prev > 0, prev * n + last, 0),
    )
    skip = count(a[:, :-1], b[:, 1:], last)
    second = count(a[:, :-1], b[:, 1:], prev)
    own = torch.zeros_like(prior)
    repeat = torch.zeros_like(prior)
    for lag in range(1, x.shape[1]):
        mask = lengths > lag
        own[ix[mask], x[mask, lengths[mask] - lag - 1]] += 1 / (1 + lag * 0.1)
        if lag >= 2:
            i = np.flatnonzero(mask & (x[ix, lengths - lag - 1] == last) & (last != 0))
            repeat[i, x[i, lengths[i] - lag]] += 1 / np.sqrt(lag)
    prior = (
        (prior * 5).log1p()
        + 1.5 * (pair * 4).log1p()
        + 0.5 * own.log1p()
        + 0.5 * skip.log1p()
        + 0.2 * second.log1p()
    )
    wide = sum(count(a[:, : 1 - j], b[:, j - 1 :], last) / j for j in range(3, 9))
    reverse = count(b, a, last)
    back = sum(
        count(a, b, np.where(lengths > j, x[ix, lengths - 1 - j], 0)) / j for j in (1, 2, 3)
    )
    return prior, [
        (wide * 2).log1p() * 0.5,
        reverse.log1p() * 0.1,
        back.log1p() * 0.1,
        (repeat * 4).log1p() * 8,
    ]


def successor_memory(a, b, last, bank, query, n, device, steps):
    """Kernel votes for training successors of the query's current video."""
    votes = torch.zeros(len(last) * n, device=device)
    for step in steps:
        target = np.zeros_like(b)
        target[:, : b.shape[1] - step + 1] = b[:, step - 1 :]
        idx = np.flatnonzero((a > 0) & (target > 0))
        idx = idx[np.argsort(a.ravel()[idx])]
        keys = a.ravel()[idx]
        start = np.searchsorted(keys, last)
        size = np.searchsorted(keys, last, "right") - start
        rows = np.repeat(np.arange(len(last)), size)
        pos = idx[np.repeat(start - np.cumsum(size) + size, size) + np.arange(len(rows))]
        for offset in range(0, len(pos), 131072):
            i = rows[offset : offset + 131072]
            j = pos[offset : offset + 131072]
            dest = torch.as_tensor(i * n + target.ravel()[j], device=device)
            # Original one-step sums were computed on CPU. Longer steps used torch.
            prod = bank[j] * query[i]
            if step == 1:
                sim = torch.as_tensor(prod.sum(1) * 0.5, device=device)
            else:
                sim = 0.5 * torch.as_tensor(prod, device=device).sum(1)
            weight = ((sim - 1) / 0.03).exp() / max(step - 1, 1)
            votes.scatter_add_(0, dest, weight)
    return (votes.view(len(last), n) * 10).log1p()


@torch.no_grad()
def extended_ranks(model, data, device, split="test"):
    model.eval()
    a, b = data["train_x"], data["train_y"]
    x = data[split + "_x"]
    n = model.n_items + 1
    lengths = (data[split + "_f"][:, :, 5] > 0).sum(1)
    ix = np.arange(len(x))
    last = x[ix, lengths - 1]
    bank = state_keys(model, data, "train", device)
    bank = bank.reshape(-1, bank.shape[-1])
    query = state_keys(model, data, split, device)[ix, lengths - 1]
    scores, features = transition_scores(a, b, x, lengths, n, device)
    scores += 16 * successor_memory(a, b, last, bank, query, n, device, [1])
    for feature in features:
        scores += feature
    scores += 2 * successor_memory(a, b, last, bank, query, n, device, [2, 3])
    y = torch.as_tensor(data[split + "_y"], device=device)
    return rank_targets(scores, y, torch.as_tensor(last, device=device)).cpu().numpy()


def run(args):
    data = preprocess(args.data)
    for seed in args.seeds:
        seed_all(seed)
        file = args.checkpoints / f"extended_{seed}.pt"
        model = WorldRecommender(int(data["n_items"])).to(args.device)
        if args.action == "train":
            fit(model, data, seed, args.device, file)
        else:
            load_weights(model, file)
            ranks = extended_ranks(model, data, args.device)
            save_metrics(args.output, "mooccubex", seed, metrics(ranks))
            np.save(args.output / f"ranks_{seed}.npy", ranks)

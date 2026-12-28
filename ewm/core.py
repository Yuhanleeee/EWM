"""Task-local Gaussian belief filter and individual transitions."""

from dataclasses import dataclass
from enum import IntEnum

import torch
from torch import Tensor, nn
from torch.nn import functional as F

DIMENSIONS = ("K", "U", "R", "M", "D", "T", "C", "E")
ACTIONS = ("none", "practice", "hint", "socratic", "worked_example", "review")


class UnsupportedQuery(ValueError):
    """The query needs evidence outside a model's registered support."""


@dataclass(frozen=True)
class ModelConfig:
    # Each key is an anchored measurement construct, not an arbitrary latent name.
    state_keys: tuple[str, ...] = ("K:fraction", "U:fraction", "R")
    outcomes: tuple[str, ...] = (
        "independent_correct",
        "assisted_correct",
        "course_pass",
    )
    context_dim: int = 3  # example: next-probe difficulty, resource availability, pace
    hidden_dim: int = 32
    action_dim: int = 8
    time_unit: str = "days"

    def __post_init__(self):
        if self.time_unit not in ("days", "event"):
            raise ValueError("time_unit must be days or event")
        if not self.state_keys or len(set(self.state_keys)) != len(self.state_keys):
            raise ValueError("state_keys must be nonempty and unique")
        # X denotes an external item/resource state, never a ninth cognitive trait.
        if any(k.split(":")[0] not in (*DIMENSIONS, "X") for k in self.state_keys):
            raise ValueError("Unknown state dimension")
        if not self.outcomes or len(set(self.outcomes)) != len(self.outcomes):
            raise ValueError("outcomes must be nonempty and unique")


@dataclass
class Belief:
    mean: Tensor  # [N,D], logit space
    variance: Tensor  # [N,D], diagonal approximation
    memory: Tensor  # [N,H], predictive, no cognitive interpretation


def observation_noise(evidence: Tensor, age: Tensor):
    # Working noise model for indicator measurements.
    return 4 / evidence.clamp_min(1) + 0.05 + 0.02 * age


class EducationWorldModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d, h, a = len(cfg.state_keys), cfg.hidden_dim, cfg.action_dim
        self.scene_embedding = nn.Embedding(3, a)
        self.scale_embedding = nn.Embedding(3, a)
        self.action_embeddings = nn.ModuleList(
            [nn.Embedding(len(ACTIONS), a) for _ in range(3)]
        )
        self.observe_memory = nn.GRUCell(4 * d, h)
        # own belief + peer/class/school beliefs + actions + scene/scale + context + dt
        self.dynamics_memory = nn.GRUCell(4 * d + 5 * a + cfg.context_dim + 1, h)
        self.delta_head = nn.Linear(h, d)
        self.process_noise = nn.Linear(h, d)
        self.outcome_head = nn.Sequential(
            nn.Linear(d + h + cfg.context_dim, h),
            nn.SiLU(),
            nn.Linear(h, len(cfg.outcomes)),
        )
        self.help_effect = nn.Parameter(torch.tensor(0.0))

    def initial(self, n: int) -> Belief:
        p = next(self.parameters())
        return Belief(
            p.new_zeros(n, len(self.cfg.state_keys)),
            p.new_ones(n, len(self.cfg.state_keys)),
            p.new_zeros(n, self.cfg.hidden_dim),
        )

    def assimilate(
        self, prior: Belief, values: Tensor, mask: Tensor, evidence: Tensor, age: Tensor
    ) -> Belief:
        # torch.where BEFORE arithmetic is essential: NaN*0 is still NaN.
        safe = torch.where(mask, values, torch.full_like(values, 0.5)).clamp(0.01, 0.99)
        logit = torch.logit(safe)
        noise = observation_noise(evidence, age)
        precision = mask.to(values.dtype) / noise
        variance = 1 / (1 / prior.variance + precision)
        mean = variance * (prior.mean / prior.variance + precision * logit)
        features = torch.cat(
            (
                torch.where(mask, safe, torch.zeros_like(safe)),
                mask.float(),
                torch.where(mask, evidence.log1p(), torch.zeros_like(evidence)),
                torch.where(mask, age.log1p(), torch.zeros_like(age)),
            ),
            dim=-1,
        )
        memory = self.observe_memory(features, prior.memory)
        memory = torch.where(mask.any(-1, keepdim=True), memory, prior.memory)
        return Belief(mean, variance, memory)

    def outcome_logits(
        self, belief: Belief, probe_context: Tensor, support=None, sample=False
    ):
        state = belief.mean
        if sample:
            state = state + belief.variance.sqrt() * torch.randn_like(state)
        logits = self.outcome_head(torch.cat((state, belief.memory, probe_context), -1))
        return logits

    def transition_individual(
        self,
        belief: Belief,
        actions: Tensor,
        context: Tensor,
        delta: Tensor | float = 1.0,
        scene: int = 0,
    ) -> Belief:
        """Same dynamic core, batched independent students, no fabricated groups.

        Supports flattened sequence batches without allocating an N by N graph.
        Group inputs are zero. The transition interval follows cfg.time_unit.
        """
        n = len(belief.mean)
        dt = torch.as_tensor(delta, device=belief.mean.device, dtype=belief.mean.dtype).expand(
            n, 1
        )
        if (dt <= 0).any():
            raise ValueError("Transition interval must be positive")
        action = torch.cat(
            [emb(actions[:, j]) for j, emb in enumerate(self.action_embeddings)], -1
        )
        state = belief.mean
        zero = torch.zeros_like(state)
        features = torch.cat(
            (
                state,
                zero,
                zero,
                zero,
                action,
                self.scene_embedding.weight[scene].expand(n, -1),
                self.scale_embedding.weight[0].expand(n, -1),
                context,
                dt.log1p(),
            ),
            -1,
        )
        memory = self.dynamics_memory(features, belief.memory)
        mean = state + 0.5 * torch.tanh(self.delta_head(memory))
        variance = (
            belief.variance + F.softplus(self.process_noise(memory)) * dt.clamp_max(30) * 0.02
        )
        return Belief(mean, variance, memory)


class WorldAction(IntEnum):
    UNKNOWN = 0
    PRESENT_ITEM = 1
    DELIVER_LESSON = 2
    TUTOR_MESSAGE = 3
    PEER_MESSAGE = 4
    MEASURE_RESPONSE = 5
    ELAPSE = 6
    VISIT_RESOURCE = 7
    GENERATE_QUESTION = 8


@dataclass
class WorldStep:
    before: Belief
    after: Belief
    action: torch.Tensor
    content: torch.Tensor | None = None

    @property
    def delta_state(self):
        return self.after.mean - self.before.mean

    @property
    def predicted_observation(self):
        return self.after.mean.sigmoid()


def masked_mse(prediction, target, mask):
    safe = torch.where(mask, target, torch.zeros_like(target))
    error = torch.where(mask, (prediction - safe).square(), torch.zeros_like(prediction))
    return error.sum() / mask.sum().clamp_min(1)


def evolution_loss(step, observed_before, observed_after, after_mask, before_mask=None):
    """Targets are measured indicators, NEVER generated latent-state 'truth'.

    Before/after MUST denote comparable coordinates for the same real entity.
    Missing temporal labels contribute no loss, not a fabricated zero change.
    Report mask counts alongside these terms; zero count means unavailable.
    """
    before_mask = torch.isfinite(observed_before) if before_mask is None else before_mask
    after_mask = after_mask & torch.isfinite(observed_after)
    change_mask = after_mask & before_mask & torch.isfinite(observed_before)
    observation = masked_mse(step.predicted_observation, observed_after, after_mask)
    measured_delta = torch.where(
        change_mask, observed_after - observed_before, torch.zeros_like(observed_after)
    )
    predicted_delta = step.predicted_observation - step.before.mean.sigmoid()
    change = masked_mse(predicted_delta, measured_delta, change_mask)
    return observation + change, {
        "next_observation_loss": observation.detach(),
        "measured_change_loss": change.detach(),
        "observed_coordinates": after_mask.sum().detach(),
        "change_coordinates": change_mask.sum().detach(),
    }


class LocalEducationWorld(nn.Module):
    """Filter indicators and condition a task-local transition on an event.

    Only the world readout uses zero context. The generation and classification
    heads can additionally read the current text through their own encoders.
    """

    def __init__(
        self,
        keys,
        history_dim,
        action_dim,
        outcomes=1,
        hidden=48,
        supported_actions=None,
    ):
        super().__init__()
        self.keys = tuple(keys)
        self.core = EducationWorldModel(
            ModelConfig(
                state_keys=tuple(keys),
                outcomes=tuple(f"task_{j}" for j in range(outcomes)),
                context_dim=hidden,
                hidden_dim=hidden,
                time_unit="event",
            )
        )
        # Preserve the original initialization order before installing the event vocabulary.
        self.core.action_embeddings = nn.ModuleList(
            [nn.Embedding(len(WorldAction), 8) for _ in range(3)]
        )
        self.initial_mean = nn.Linear(history_dim, len(keys))
        self.initial_variance = nn.Linear(history_dim, len(keys))
        self.initial_memory = nn.Linear(history_dim, hidden)
        self.action_context = nn.Sequential(nn.Linear(action_dim, hidden), nn.Tanh())
        self.hidden = hidden
        self.supported_actions = frozenset(
            int(a) for a in (WorldAction if supported_actions is None else supported_actions)
        )

    def initial(self, history=None, n=None):
        if history is None:
            return self.core.initial(n)
        return Belief(
            self.initial_mean(history),
            F.softplus(self.initial_variance(history)) + 0.05,
            torch.tanh(self.initial_memory(history)),
        )

    def observe(self, belief, values, mask=None, evidence=None):
        mask = torch.isfinite(values) if mask is None else mask & torch.isfinite(values)
        evidence = torch.ones_like(values) if evidence is None else evidence
        return self.core.assimilate(belief, values, mask, evidence, torch.zeros_like(values))

    def advance(self, belief, action, content, *, delta=1.0):
        if isinstance(action, int):
            action = torch.full(
                (len(content),), action, device=content.device, dtype=torch.long
            )
        if action.shape != (len(content),):
            raise ValueError("One actual action kind per entity required")
        if not set(action.detach().cpu().tolist()) <= self.supported_actions:
            raise UnsupportedQuery(
                "This task has no recorded evidence for the requested action kind"
            )
        scopes = torch.zeros(len(content), 3, dtype=torch.long, device=content.device)
        scopes[:, 0] = action
        after = self.core.transition_individual(
            belief, scopes, self.action_context(content), delta
        )
        return WorldStep(belief, after, action, content)

    def readout(self, belief):
        zeros = belief.mean.new_zeros(len(belief.mean), self.hidden)
        return self.core.outcome_logits(belief, zeros)

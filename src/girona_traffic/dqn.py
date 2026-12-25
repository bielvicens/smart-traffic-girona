"""Double DQN with one network shared by every junction, scoring each phase.

Scoring phases one by one makes the same weights serve junctions with two or three of them.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn

from girona_traffic.env import FEATURES, MAX_PHASES

HIDDEN = 64


class PhaseScorer(nn.Module):
    """A score per phase from its own features and the mean of the junction's phases."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(FEATURES, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, HIDDEN), nn.ReLU()
        )
        self.head = nn.Sequential(nn.Linear(2 * HIDDEN, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 1))

    def forward(self, features: torch.Tensor, exists: torch.Tensor) -> torch.Tensor:
        """(batch, phases, FEATURES) and (batch, phases) bool -> (batch, phases)."""
        encoded = self.encoder(features)
        weights = exists.unsqueeze(-1).to(encoded.dtype)
        context = (encoded * weights).sum(dim=1, keepdim=True) / weights.sum(dim=1, keepdim=True)
        return self.head(torch.cat((encoded, context.expand_as(encoded)), dim=-1)).squeeze(-1)


def double_dqn_target(
    rewards: torch.Tensor,
    next_online: torch.Tensor,
    next_target: torch.Tensor,
    next_mask: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    """The online network picks the next valid action and the target network values it.

    Episodes only end by time limit, so every transition bootstraps.
    """
    best = next_online.masked_fill(~next_mask, -torch.inf).argmax(dim=1, keepdim=True)
    return rewards + gamma * next_target.gather(1, best).squeeze(1)


def epsilon_at(decision: int, total: int, final: float = 0.05, fraction: float = 0.3) -> float:
    """Linear from 1 to `final` over the first `fraction` of the decisions."""
    return max(final, 1.0 - (1.0 - final) * decision / (fraction * total))


class ReplayBuffer:
    """A ring of single-junction transitions."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.features = np.zeros((capacity, MAX_PHASES, FEATURES), np.float32)
        self.exists = np.zeros((capacity, MAX_PHASES), bool)
        self.actions = np.zeros(capacity, np.int64)
        self.rewards = np.zeros(capacity, np.float32)
        self.next_features = np.zeros_like(self.features)
        self.next_mask = np.zeros_like(self.exists)
        self._next = 0
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def add(self, features, exists, actions, rewards, next_features, next_mask) -> None:
        """One row per junction."""
        rows = (self._next + np.arange(len(actions))) % self.capacity
        self.features[rows] = features
        self.exists[rows] = exists
        self.actions[rows] = actions
        self.rewards[rows] = rewards
        self.next_features[rows] = next_features
        self.next_mask[rows] = next_mask
        self._next = (self._next + len(actions)) % self.capacity
        self._size = min(self._size + len(actions), self.capacity)

    def sample(self, size: int, generator: np.random.Generator) -> tuple[np.ndarray, ...]:
        rows = generator.integers(self._size, size=size)
        return tuple(
            array[rows]
            for array in (
                self.features,
                self.exists,
                self.actions,
                self.rewards,
                self.next_features,
                self.next_mask,
            )
        )


class DQNAgent:
    def __init__(
        self,
        seed: int = 0,
        *,
        gamma: float = 0.98,
        learning_rate: float = 5e-4,
        batch_size: int = 256,
        capacity: int = 200_000,
        learning_starts: int = 10_000,
        tau: float = 0.005,
        max_grad_norm: float = 10.0,
    ) -> None:
        torch.manual_seed(seed)
        self.generator = np.random.default_rng(seed)
        self.online = PhaseScorer()
        self.target = copy.deepcopy(self.online).requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=learning_rate)
        self.buffer = ReplayBuffer(capacity)
        self.gamma = gamma
        self.batch_size = batch_size
        self.learning_starts = learning_starts
        self.tau = tau
        self.max_grad_norm = max_grad_norm

    def act(
        self, features: np.ndarray, exists: np.ndarray, mask: np.ndarray, epsilon: float = 0.0
    ) -> np.ndarray:
        """The best valid phase of each junction, or a random valid one with chance `epsilon`."""
        with torch.no_grad():
            scores = self.online(torch.from_numpy(features), torch.from_numpy(exists)).numpy()
        actions = np.where(mask, scores, -np.inf).argmax(axis=1)
        if epsilon > 0:
            random = np.where(mask, self.generator.random(mask.shape), -1.0).argmax(axis=1)
            explore = self.generator.random(len(actions)) < epsilon
            actions = np.where(explore, random, actions)
        return actions

    def remember(self, features, exists, actions, rewards, next_features, next_mask) -> None:
        self.buffer.add(features, exists, actions, rewards, next_features, next_mask)

    def update(self) -> float | None:
        """One gradient step, once the buffer holds `learning_starts` transitions."""
        if len(self.buffer) < self.learning_starts:
            return None
        features, exists, actions, rewards, next_features, next_mask = map(
            torch.from_numpy, self.buffer.sample(self.batch_size, self.generator)
        )
        with torch.no_grad():
            target = double_dqn_target(
                rewards,
                self.online(next_features, exists),
                self.target(next_features, exists),
                next_mask,
                self.gamma,
            )
        scores = self.online(features, exists).gather(1, actions.unsqueeze(1)).squeeze(1)
        loss = nn.functional.smooth_l1_loss(scores, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), self.max_grad_norm)
        self.optimizer.step()
        with torch.no_grad():
            for slow, fast in zip(self.target.parameters(), self.online.parameters(), strict=True):
                slow.lerp_(fast, self.tau)
        return loss.item()

    def save(self, path: Path, variant: str) -> None:
        """The weights needed to act, not to resume training."""
        torch.save({"variant": variant, "state": self.online.state_dict()}, path)

    def load(self, path: Path) -> str:
        checkpoint = torch.load(path, weights_only=True)
        self.online.load_state_dict(checkpoint["state"])
        self.target.load_state_dict(checkpoint["state"])
        return checkpoint["variant"]

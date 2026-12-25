from __future__ import annotations

import numpy as np
import pytest
import torch

from girona_traffic.dqn import (
    DQNAgent,
    PhaseScorer,
    ReplayBuffer,
    double_dqn_target,
    epsilon_at,
)


def random_states(rng, junctions=200):
    features = rng.random((junctions, 3, 7)).astype(np.float32)
    exists = np.ones((junctions, 3), bool)
    exists[rng.random(junctions) < 0.5, 2] = False
    mask = exists & (rng.random((junctions, 3)) < 0.5)
    mask[:, 0] = True
    return features, exists, mask


@pytest.mark.parametrize("epsilon", [0.0, 0.5, 1.0])
def test_never_picks_a_masked_action(epsilon) -> None:
    features, exists, mask = random_states(np.random.default_rng(0), 500)
    agent = DQNAgent(seed=0)
    for _ in range(5):
        actions = agent.act(features, exists, mask, epsilon)
        assert mask[np.arange(500), actions].all()


def test_exploration_tries_every_valid_phase() -> None:
    features, exists, _ = random_states(np.random.default_rng(0), 300)
    agent = DQNAgent(seed=0)
    assert set(agent.act(features, exists, exists, 1.0).tolist()) == {0, 1, 2}


def test_double_dqn_target_matches_a_hand_calculation() -> None:
    rewards = torch.tensor([-1.0, 2.0])
    online = torch.tensor([[1.0, 5.0, 9.0], [4.0, 3.0, 0.0]])
    target = torch.tensor([[10.0, 20.0, 30.0], [7.0, 100.0, 1.0]])
    mask = torch.tensor([[True, True, False], [True, True, True]])

    # row 0: phase 2 is masked and the online network picks 1, worth 20 to the target one;
    # row 1: the online network picks 0, worth 7, although the target maximum is 100
    result = double_dqn_target(rewards, online, target, mask, gamma=0.9)

    assert result.tolist() == pytest.approx([-1 + 0.9 * 20, 2 + 0.9 * 7])


def phases(rows):
    exists = torch.ones(rows, 3, dtype=torch.bool)
    exists[rows // 2 :, 2] = False
    return torch.rand(rows, 3, 7), exists


def test_permuting_phases_permutes_the_scores() -> None:
    network = PhaseScorer()
    features, exists = phases(8)
    order = [2, 0, 1]

    scores = network(features, exists)
    permuted = network(features[:, order], exists[:, order])

    torch.testing.assert_close(permuted, scores[:, order])


def test_a_missing_phase_does_not_influence_the_others() -> None:
    network = PhaseScorer()
    features, exists = phases(8)
    changed = features.clone()
    changed[4:, 2] = 100.0

    torch.testing.assert_close(network(changed, exists)[4:, :2], network(features, exists)[4:, :2])


def add_step(buffer, value):
    features, exists, mask = random_states(np.random.default_rng(value), 10)
    buffer.add(features, exists, np.zeros(10, int), np.full(10, value), features, mask)


def test_the_buffer_overwrites_the_oldest_transitions() -> None:
    buffer = ReplayBuffer(capacity=25)
    for value in range(3):
        add_step(buffer, value)

    assert len(buffer) == 25
    assert sorted(buffer.rewards.tolist()) == [0] * 5 + [1] * 10 + [2] * 10
    assert set(buffer.sample(500, np.random.default_rng(0))[3].tolist()) == {0, 1, 2}


def test_learning_starts_when_the_buffer_is_warm_and_the_target_follows_slowly() -> None:
    features, exists, mask = random_states(np.random.default_rng(1), 10)
    agent = DQNAgent(seed=0, learning_starts=20, batch_size=8, tau=0.005)
    agent.remember(features, exists, np.zeros(10, int), -np.ones(10), features, mask)
    assert agent.update() is None

    agent.remember(features, exists, np.zeros(10, int), -np.ones(10), features, mask)
    before = [parameter.clone() for parameter in agent.target.parameters()]
    assert agent.update() > 0

    pairs = zip(before, agent.target.parameters(), agent.online.parameters(), strict=True)
    for old, new, online in pairs:
        torch.testing.assert_close(new, 0.995 * old + 0.005 * online)


def test_exploration_decays_over_the_first_thirty_percent() -> None:
    assert epsilon_at(0, 1000) == 1.0
    assert epsilon_at(150, 1000) == pytest.approx(0.525)
    assert epsilon_at(300, 1000) == pytest.approx(0.05)
    assert epsilon_at(900, 1000) == pytest.approx(0.05)


def toy_states(rng, junctions):
    """A junction whose only information is the queue of each phase."""
    exists = np.ones((junctions, 3), bool)
    exists[junctions // 2 :, 2] = False
    features = np.zeros((junctions, 3, 7), np.float32)
    features[:, :, 0] = rng.random((junctions, 3)) * exists
    return features, exists


# An untrained network is often monotone in the queue and would pass one direction by chance,
# so it has to learn both.
@pytest.mark.parametrize("direction", [1, -1], ids=["longest", "shortest"])
def test_learns_which_queue_to_serve(direction) -> None:
    torch.set_num_threads(1)
    rng = np.random.default_rng(0)
    agent = DQNAgent(seed=0, gamma=0.5, learning_starts=256, capacity=20_000)
    features, exists = toy_states(rng, 10)
    for _ in range(1500):
        actions = agent.act(features, exists, exists, 1.0)
        rewards = direction * features[np.arange(10), actions, 0]
        next_features, _ = toy_states(rng, 10)
        agent.remember(features, exists, actions, rewards, next_features, exists)
        agent.update()
        features = next_features

    features, exists = toy_states(rng, 2000)
    chosen = agent.act(features, exists, exists, 0.0)

    best = np.where(exists, direction * features[:, :, 0], -np.inf).argmax(axis=1)
    assert np.mean(chosen == best) > 0.95


def test_a_saved_agent_makes_the_same_decisions(tmp_path) -> None:
    features, exists, mask = random_states(np.random.default_rng(2), 100)
    agent, other = DQNAgent(seed=0), DQNAgent(seed=1)
    path = tmp_path / "agent.pt"

    agent.save(path, variant="dqn")

    assert other.load(path) == "dqn"
    assert (other.act(features, exists, mask) == agent.act(features, exists, mask)).all()

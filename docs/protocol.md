# Evaluation protocol

Written and committed before any test demand was generated. Anything done differently afterwards is
listed in the report as a deviation.

## Question

Can a learned signal controller reduce vehicle waiting time, compared with well tuned classical
controllers, at the ten signalised junctions with a choice of phase in the Gran Via / Eixample area
of Girona, simulated with SUMO 1.27.1?

- **Primary.** A shared Double DQN against max-pressure, the best baseline on development demand
  (chosen before the test; `primary` in `configs/control.json`).
- **Secondary.** The same DQN against tuned actuated and tuned fixed-time control.
- **Exploratory.** Three ablations of the DQN, and a central PPO agent.

## Environment and common rules

- Ten controlled junctions. The four traffic lights with a single green keep their imported program
  under every controller.
- Minimum green 10 s, then 3 s yellow and 1 s all-red. No teleporting.
- The DQN, PPO and max-pressure decide every 5 s. Actuated control is SUMO's own and can react every
  second.
- An episode has 3600 s of demand and runs until the network is empty, at most 7200 s.
- The imported plan (`fixed_default`) is reported as a reference but **does not follow the common
  rules**: it has no 1 s all-red after each green and one green of 6 s.

## Metrics

Main: `waiting_time`, the mean over every vehicle due in the episode of its halted time plus its
insertion delay. Vehicles that never finish or never enter are included.

Also reported: travel time, stops, 95th percentile and maximum waiting time, CO2 per vehicle,
unfinished vehicles and teleports. In `incident` the closed edge dominates the maximum waiting time,
so it is not used there to judge fairness.

## Baselines

Tuned on `low`, `normal`, `peak` and `variable` with demand seeds 15000-15002, lowest mean waiting
time (full grid in `experiments/control/tuning.csv`, winners in `configs/control.json`).

| Baseline | Configuration | Development waiting time |
|---|---|---:|
| max-pressure | theta 0, moving vehicle = 0.5 halted, maximum red 45 s | 9.0 s |
| actuated | max gap 3 s, maximum green 60 s | 13.3 s |
| fixed time | 42 s common cycle, offset 0, offsets not optimised | 22.1 s |
| imported plan | 90 s cycle, not tuned | 31.5 s |

## Learned controllers

- **DQN.** One network shared by all junctions scores each phase (encoder 7-64-64, context = mean of
  the phases, head 64-1). Double DQN, gamma 0.98, Adam 5e-4, batch 256, buffer 200,000, learning
  from 10,000 transitions, Polyak 0.005, Huber loss, gradient norm 10, epsilon from 1 to 0.05 over
  the first 30 % of decisions. Reward: minus the halted vehicles on the junction's approaches.
- **PPO.** One agent for the ten junctions (210 inputs, ten choices), stable-baselines3 defaults
  except gamma 0.98, learning rate 3e-4, one update per episode, batches of 240. Mean reward.
- **Training demand.** 200 episodes per run. Three 20-minute blocks with a departure period drawn
  log-uniformly in [2, 12] s; routes of seeds 10000-10119 in an order set by the training seed.
- **Checkpoint.** Every 25 episodes and after the last one, the greedy policy runs on `low`,
  `normal`, `peak` and `variable` with seeds 15000 and 15001. The checkpoint with the lowest mean
  waiting time is kept. No hyperparameter is changed after this file is committed.

## Matrix

| Variant | Change | Training seeds | Test demand seeds |
|---|---|---|---|
| `dqn` | - | 0-4 | 20000-20019 |
| `dqn_pressure` (A1) | reward = minus the absolute pressure of the junction | 0-2 | 20000-20009 |
| `dqn_normal` (A2) | trains on 120 routes of the `normal` scenario | 0-2 | 20000-20009 |
| `dqn_aggregated` (A3) | each phase sees the junction totals | 0-2 | 20000-20009 |
| `ppo` | v1 architecture on the corrected environment | 0-2 | 20000-20009 |
| four baselines | - | - | 20000-20019 |

## Test

Seven scenarios. `low`, `normal`, `peak` and `variable` lie within the training range. `incident`,
`surge` (a departure every 1.5 s) and `directional` (most trips eastwards) are never trained on or
tuned on. Scenarios with the same seed have independent demand, except `incident`, which is on
purpose the demand of `normal` with a road closed from 1200 s to 1800 s.

2100 episodes. The evaluation runs once with everything frozen. If it has to be repeated because of
a bug, the report says so.

## Statistics

- **Change.** For every demand seed and scenario,
  `(waiting of the controller - waiting of the reference) / waiting of the reference`, each side
  averaged over its training seeds; then the mean over demand seeds and the seven scenarios, all
  with the same weight. Negative is better.
- **Interval.** 95 % percentile bootstrap, 10,000 resamples. Training seeds are resampled within
  each side. Demand seeds are resampled whole, with all their scenarios, jointly for both sides.
- **Decision.** "Better" or "worse" only if the interval excludes zero. Otherwise "no evidence of a
  difference", which does not mean equivalence.
- **Per scenario.** Two-sided paired Wilcoxon signed-rank test on the 20 demand seeds (mean over
  training seeds), Holm-corrected over the seven scenarios of each reference.
- **Training seeds.** All five DQN runs are reported one by one against max-pressure, including the
  worst. Five is few, and the report says so.
- **Ablations.** Each variant against the DQN on the ten demand seeds they share, with its interval
  and without strong claims. A3 can only support "removing the per-phase detail makes X worse" (or
  does not).
- **PPO.** Reported against the baselines as the v1 architecture on the corrected environment. It
  differs from the DQN in algorithm, action space, parameter sharing and use of data at once, so it
  supports no causal statement about centralisation.

## Failures and exclusions

No seed or episode is excluded. A gridlock counts through its waiting time. A training run that is
interrupted starts again from its first episode with the same seed. `scripts/evaluate.py` refuses to
start until all 17 runs have reached episode 200, and refuses to reuse rows of other weights.

## Known before the test

Development figures only, not evidence. A 60-episode DQN pilot (seed 0) beat tuned fixed time; on
the current validation routes its checkpoint waits 7.45 s against 9.15 s for max-pressure. Baselines
and checkpoints are both selected on development demand, so development figures are optimistic.
Untrained networks vary widely between seeds, and PPO learns much more slowly than the DQN.

## Order of work

1. `python scripts/run_matrix.py`
2. `python scripts/evaluate.py` (generates the test demand and records its hashes on first use)
3. `python scripts/analyze.py`
4. `python scripts/make_figures.py`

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

---

# Addendum: confirmation of a corrected DQN

**Written after the test.** Nothing above this line has been changed, and the results of the test
stay as they are. No demand with seeds 30000 or higher had been generated when this version was
committed.

The plan changed twice before being run, always after the test:

| Version | Commit (25 December 2026) | Primary comparison | Why it changed |
|---|---|---|---|
| 1 | `675c9d5`, 13:59 | `dqn_max_red` against max-pressure, **seven** scenarios, estimator of the test; without `surge` as secondary | |
| 2 | `cd2b132`, 14:27 | `dqn_occfix_max_red` against max-pressure, **without `surge`**, estimator of the test | The occupancy was corrected and the demand seeds went from 20 to 50. The estimator of the test turned out to be biased when locks are rare (below), so `surge` was taken out |
| 3 | this one | `dqn_occfix_max_red` against max-pressure, **seven** scenarios, geometric mean | An independent review asked for a primary comparison over the seven scenarios, so that `surge`, where the DQN failed, is in it. The estimator is replaced instead of the scenario |

Version 3 was written while `dqn_occfix` was training. None of its results was used.

The figures below come from `python scripts/check_addendum.py`, which runs no simulation.

## What the test showed

The DQN beat max-pressure in five of seven scenarios, but 16 of its 700 episodes collapsed (ended
with vehicles still in the network): 14 of 100 in `surge`, with all five training seeds, and 2 of
100 in `incident`. Max-pressure and actuated control had none in 20 episodes per scenario. The
primary comparison was therefore inconclusive.

## Diagnosis

Development demand only: `surge` 15000-15099 and `incident` 15000-15099. Episodes in
`experiments/control/diagnosis/episodes.csv`.

| `surge` | Episodes | Collapsed | Started at a controlled junction | Started in the unsignalised loop |
|---|---:|---:|---:|---:|
| DQN (5 training seeds x 40) | 200 | 24 | 18 | 6 |
| DQN with maximum red (same episodes) | 200 | 11 | 0 | 11 |
| max-pressure (100 demand seeds) | 100 | 5 | 0 | 5 |

There are two different failures:

1. **The DQN never ends a red (18 of 24, and the one collapse in 500 `incident` episodes).** It has
   no maximum red. It can keep a green whose exit is full while the queue it holds at red is the
   one that has to move first, so neither moves. Its observation then saturates (waiting time at
   500 s, timers at 300 s) and stops changing, and so does its greedy action. In the purest case,
   kept as a regression test, a single vehicle waited 3500 s at a red light with the rest of the
   junction empty.
2. **The network locks by itself (the rest).** Three unsignalised junctions some 40 m apart, about
   200 m or more from any controlled one, block each other in a ring at `surge` demand. It happens
   under max-pressure too, in about 5 % of episodes. Its absence from the 20 test episodes is
   compatible with that rate (probability 0.36). No signal controller of this study can undo it.

The downstream occupancy the DQN observes is 100 times smaller than intended, because SUMO returns
a fraction where its documentation says a percentage. Whether that contributes to the first failure
is one of the questions below.

The second at which each lock starts was obtained for this table with a one-off classifier. The
confirmation uses `lock_starts` in `confirmation.py`, which applies the same rule but a slightly
different list of loop edges, so the times in `episodes.csv` can differ from it.

## Two corrections, alone and together

| Controller | Occupancy | Maximum red | Training |
|---|---|---|---|
| `dqn` | as in the test | none | weights of the test |
| `dqn_max_red` | as in the test | 45 s | weights of the test |
| `dqn_occfix` | 0 to 1 | none | new, seeds 0-4 |
| `dqn_occfix_max_red` | 0 to 1 | 45 s | the weights of `dqn_occfix` |

- **Maximum red.** The rule max-pressure already had: a phase with vehicles that has been red for
  45 s is served next, the longest red first, respecting the minimum green. The 45 s are those of
  the baseline, not tuned for the DQN. On development demand 30, 45, 60, 90 and 120 s all wait less
  than max-pressure on average over the four tuning scenarios (8.0, 7.7, 7.6, 7.5 and 7.4 s against
  9.0 s; `experiments/control/diagnosis/max_red_sweep.csv`). It has a cost where nothing was wrong:
  about 10 % more waiting than `dqn` outside `surge` on development demand. In `incident` it has
  only been tried on 16 development episodes, one of them the one where `dqn` collapsed.
- **Occupancy.** `dqn_occfix` observes the mean occupancy of the exits of each phase between 0 and
  1, each lane capped at 1. Everything else is as for `dqn`: network, hyperparameters, 200
  episodes, training demand and its order, checkpoint rule. The old observation is unchanged.
- Max-pressure has the same maximum red. Actuated control has a 60 s maximum green and fixed time a
  42 s cycle, so none of the references can hold a red for ever.
- `surge` and `incident` are no longer unseen: they motivated the corrections.

## Confirmation

The four DQN controllers (training seeds 0-4), max-pressure, actuated and fixed time, the last three
as in the test. Seven scenarios, demand seeds 30000-30049, never used before. 8050 episodes, run
once, whatever the training curves of `dqn_occfix` look like. No episode is excluded.

### Primary comparison

**`dqn_occfix_max_red` against max-pressure: geometric mean of the change in waiting time over the
seven scenarios**, `exp(mean(log treatment - log reference)) - 1`. The logarithm is taken of the
mean waiting time of each episode, before averaging training seeds; every training seed, demand
seed and scenario weighs the same. The interval is a 95 % percentile bootstrap that resamples as in
the original protocol. "Better" or "worse" only if it excludes zero.

- **Why this controller.** It is the one with every known defect corrected and with the same
  safeguard as its reference. It was chosen before it was trained.
- **Why not the estimator of the test.** It averages one ratio per demand seed. The network locks by
  itself in about 5 % of `surge` episodes and multiplies their waiting time by 5 to 92. A lock of
  the DQN raises its ratio without limit, while a lock of max-pressure lowers it by 100 % at most.
  Drawing both sides from the same 100 max-pressure episodes, two identical controllers differ by
  +264 % on average in `surge`, +38 % over the seven scenarios. With the geometric mean they
  differ by +1 % in `surge`.

Two warnings:

1. **It gives little weight to collapses.** With it, the DQN of the test would have come out 17.3 %
   better than max-pressure in spite of its 16 collapses. The primary result must therefore always
   be quoted together with the collapse rate against max-pressure (all scenarios and `surge`, the
   two rows that follow it in the table). A better geometric mean with more collapses is not a
   better controller.
2. **It was chosen after the test and favours the learned controller** more than the original one.
   It applies to the new demand only. It must not be used to reinterpret the +84 % of the test,
   which stands as the result of the plan that was fixed beforehand.

### Secondary comparisons

Bootstrap p-values (10,000 resamples, two-sided), with Holm's correction over these eight. The
verdict uses the corrected p-value at 0.05; the intervals shown are not corrected.

| | Treatment | Reference | Measure | Scenarios | Question |
|---|---|---|---|---|---|
| S1 | `dqn_occfix_max_red` | max-pressure | waiting | without `surge` | The primary comparison of version 2 |
| S2 | `dqn_max_red` | max-pressure | waiting | without `surge` | Is the maximum red enough, without training? |
| S3 | `dqn_occfix_max_red` | `dqn_max_red` | waiting | without `surge` | Does seeing full exits help? |
| S4 | `dqn_occfix_max_red` | actuated | waiting | without `surge` | |
| S5 | `dqn_occfix_max_red` | fixed time | waiting | without `surge` | |
| S6 | `dqn_max_red` | `dqn` | collapses at junctions | `surge` | Does the maximum red remove them? |
| S7 | `dqn_occfix` | `dqn` | collapses at junctions | `surge` | Did the wrong occupancy cause them? |
| S8 | `dqn_occfix_max_red` | `dqn_occfix` | collapses at junctions | `surge` | As S6, with the new weights |

"Waiting" is the estimator of the test. Outside `surge` no episode locked under max-pressure on
development demand, so its bias should not matter there.

**Expected.** Better in the primary comparison, S1, S2, S4, S5 and S6. No expectation for S3 and S7.
S8 depends on S7: if the occupancy alone removes the collapses, there is nothing left to remove.

### Collapses

An episode collapses if it ends with `unfinished > 0`. Counts are reported for every controller and
scenario, separated by origin: a **controlled junction** or the **unsignalised loop**, whichever
holds the vehicle that stopped first among those that have not moved for 600 s at the end. Rates are
compared in percentage points, resampling training seeds and demand seeds; two controllers with the
same weights resample their training seeds together.

Collapses in the loop are expected in about 5 % of `surge` episodes under **every** controller. They
are compared with max-pressure for description only. An episode locked first at a junction cannot be
counted in the loop, so removing the first kind can raise the second.

### Descriptive, without claims

- The primary pair over the seven scenarios with the estimator of the test, and with the ratio of
  the means over demand seeds. Both are biased upwards by rare locks (two identical controllers in
  `surge` differ by +264 % and +36 % on average).
- The geometric mean of the other three DQN controllers against max-pressure; `dqn_max_red` and
  `dqn_occfix` against `dqn` without `surge`; all the collapses in `surge`, and those of the loop,
  against max-pressure.
- Every scenario on its own for `dqn_occfix_max_red`, and every training seed of the four DQN
  controllers: geometric mean and interval, **without a verdict**. The Wilcoxon tests per scenario
  use the same logarithms, with Holm over the seven scenarios of each reference.
- Every metric of the original protocol.

### Limits known in advance

Resampling the development episodes, 50 demand seeds detect S6 about four times out of five even
at the strictest Holm threshold. The power of S3 and S7 is unknown. Five training seeds are few.

## Order of work

1. `python scripts/run_matrix.py --runs occfix`
2. `python scripts/confirm.py`, which refuses to start before the five runs are finished, generates
   the demand and records its hashes.

Results go to `experiments/control/confirmation.csv` and `experiments/control/confirmation_tables/`
(`planned` holds the comparisons above). The files of the test are not touched.

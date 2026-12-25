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
stay as they are. This addendum was committed before any demand with seeds 30000 or higher was
generated.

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
   no maximum red. In 8 of the 10 cases examined it was holding a green whose exit was full, while
   the queue it kept red was part of what had to move first, so neither moved; in the other 2 the
   approach with green was simply empty. Its observation then saturates (waiting time at 500 s,
   timers at 300 s) and stops changing, and so does its greedy action. In the purest case a single
   vehicle waited 3500 s at a red light with the rest of the junction empty. A saturated waiting
   time never appeared in 864,000 junction decisions on training demand with the final weights and
   5 % of random actions; in collapsed episodes it is 30 % of them. Random actions (5 %) or a maximum red end most of these locks.
2. **The network locks by itself (the rest).** Three unsignalised junctions some 40 m apart, about
   200 m or more from any controlled one, block each other in a ring at `surge` demand. It happens under
   max-pressure too, in about 5 % of episodes. Its absence from the 20 test episodes is compatible
   with that rate (probability 0.36). No signal controller of this study can undo it.

The downstream occupancy the DQN observes is 100 times smaller than intended, because SUMO returns
a fraction where its documentation says a percentage. The DQN was in practice blind to full exits
(removing the feature changes 0.1 % of its actions). It probably contributes to the first failure;
showing it would need retraining, which is not done here.

## The corrected variant

`dqn_max_red`: the same weights as `dqn`, without retraining, under the rule max-pressure already
had. A phase with vehicles that has been red for 45 s is served next, the longest red first,
respecting the minimum green. The original `dqn` is kept and evaluated next to it.

- The 45 s are those of the max-pressure baseline, not tuned for the DQN. On development demand
  30, 45, 60, 90 and 120 s all wait less than max-pressure on average over the four tuning
  scenarios (8.0, 7.7, 7.6, 7.5 and 7.4 s against 9.0 s); 90 or 120 s would be slightly better
  (`experiments/control/diagnosis/max_red_sweep.csv`).
- The comparison with max-pressure is between two controllers with the same safeguard. Actuated
  control has a 60 s maximum green and fixed time a 42 s cycle, so none can hold a red for ever.
- The safeguard costs waiting time where nothing was wrong: about 10 % more than the original DQN
  outside `surge` on development demand.
- `surge` and `incident` are no longer unseen for this variant: they motivated the correction.

## Confirmation

- **Controllers.** `dqn` and `dqn_max_red` (training seeds 0-4), max-pressure, actuated and fixed
  time, all with the configuration of the test. Seven scenarios, demand seeds 30000-30019, never
  used before. 1820 episodes, run once.
- **Primary comparison.** `dqn_max_red` against max-pressure: change of the mean waiting time over
  the seven scenarios, with the estimator, interval and decision rule of the original protocol.
- **Hypotheses.** (H1) `dqn_max_red` waits less than max-pressure. (H2) It has fewer collapses
  started at a controlled junction than `dqn` in `surge`; zero are expected.
- **Secondary.** The same change against actuated, fixed time and `dqn`; the four of them again
  without `surge`; every scenario on its own with Holm-corrected Wilcoxon tests (seven per
  reference); every training seed against max-pressure.
- **Collapses.** Episodes with `unfinished > 0`, always reported for every controller and scenario.
  Differences in rate, in percentage points, use a bootstrap that resamples training seeds and
  demand seeds. A collapse starts at a controlled junction or in the loop according to where a
  vehicle that has not moved for 600 s at the end stopped first.
- **Also reported.** Every metric of the original protocol. No episode is excluded.

**Expected limits, stated in advance.** The network lock should hit about one in twenty `surge`
episodes under every controller, and one such episode can multiply its waiting time by 5 to 90. The
primary comparison can therefore come out inconclusive again; this is why the version without
`surge` is fixed here, as secondary. Resampling the development episodes, 20 demand seeds detect H2
about half of the time, and the difference in all collapses in `surge` about 6 % of the time. "No
evidence of a difference" in collapses must not be read as "the correction does not work", nor the
other way round.

Run with `python scripts/confirm.py`. Results go to `experiments/control/confirmation.csv` and
`experiments/control/confirmation_tables/`; the original files are not touched.

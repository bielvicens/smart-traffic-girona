# Learned traffic-signal control in a SUMO simulation of central Girona

## Abstract

Can a learned controller reduce vehicle waiting time at ten signalised junctions, compared with
well tuned classical controllers? The test bed is a SUMO simulation built from OpenStreetMap data
of the Gran Via / Eixample area of Girona, with synthetic demand. It is not calibrated against the
real city.

1. A first version of this project was **invalid**: the agents were trained and evaluated on
   different signal programs, among other errors.
2. The study was rebuilt, with a protocol committed to git before the test demand existed. In that
   test there was **no evidence of a difference** between a parameter-shared Double DQN and
   max-pressure control (waiting time +84 %, 95 % CI -13 to +329 %). The DQN waited less in five of
   seven scenarios, but 16 of its 700 episodes gridlocked, under very high demand (`surge`) and
   during a road closure (`incident`).
3. The failures were diagnosed on development demand and a confirmation was run on 50 new demand
   seeds. **Its plan was written after the test**, and its primary estimator is more favourable to
   the learned controller than the original one. The DQN with both corrections, a 45 s maximum red
   and a fixed observation, waited **15.3 % less** than max-pressure (geometric mean, 95 % CI 12.3
   to 17.7 % less). It still gridlocked in 13 of 250 `surge` episodes (max-pressure: 1 of 50), all
   starting at unsignalised junctions, and once at a signalised junction in `incident`. A secondary
   comparison without `surge`, with the original estimator, shows no evidence of a difference
   (-2.5 %, 95 % CI -17.8 to +70.9 %).
4. The maximum red removed the gridlocks that start at signalised junctions in `surge`, at the cost
   of about 10 % more waiting elsewhere. Correcting the observation bug did not remove them.

## 1. Introduction

Adaptive signal control is a popular target for reinforcement learning (RL). It is also easy to
evaluate badly: against weak baselines, on the training demand, with one seed, or with a simulator
loop that differs between training and evaluation. The first version of this project did several of
these things. This report describes the rebuilt study, including what failed in it.

The questions of the protocol ([docs/protocol.md](../docs/protocol.md)):

- **Primary.** Does a shared Double DQN reduce waiting time compared with max-pressure?
- **Secondary.** Compared with tuned actuated and tuned fixed-time control?
- **Exploratory.** What do the reward, the training demand and the per-phase observation contribute,
  and how does a central PPO agent do?

## 2. Related work

- **Max-pressure** (Varaiya, 2013) chooses phases from local queues only and maximises throughput in
  a store-and-forward queueing model. It uses local information, like
  a learned controller, and needs no training, so it is the key baseline here. The DQN here also sees
  accumulated waiting time and exit occupancy. The version used is a practical variant (section 5.1).
- **PressLight** (Wei et al., 2019) designs the reward and state of an RL agent from max-pressure
  theory, for arterial networks.
- **FRAP** (Zheng et al., 2019) is a network built on competition between phases, invariant to flips
  and rotations of the traffic. The scorer used here is much simpler: one network applied to every
  phase, so that reordering the phases reorders the scores.
- **MPLight** (Chen et al., 2020) combines a pressure reward with parameter sharing and scales to
  2,510 signals.
- **sumo-rl** (Alegre, 2019) wraps SUMO as an RL environment. This project has its own environment,
  to control signal transitions exactly.

Apart from the max-pressure variant, none of these methods is reimplemented, and no comparison with their published figures is possible.

## 3. What was wrong in v1

The code of v1 is at the tag `v1.0` (commit `5049337`). Its figures are archived in
[experiments/v1/](../experiments/v1/README.md). It reported that, against fixed time, DQN reduced
waiting time by 8.79 %, PPO by 5.98 % and actuated control by 63.30 %. **None of these figures is
valid.**

1. Training used a temporary copy of the network whose green phases lasted 3605 s. Evaluation used
   the original network, whose programs kept advancing on their own, so the displayed phase often
   differed from the commanded one.
2. In the training network the four single-green lights never turned red; in the fixed-time baseline
   they did.
3. During evaluation, transition seconds were simulated outside the sampled loop, and after 3600 s
   transitions received no simulation time.
4. The observation summed all lanes of a junction, so the agent could not tell which direction had
   the queue.
5. On three-phase junctions, skipping a phase displayed the yellow of the skipped phase.
6. The time limit was reported as termination instead of truncation.
7. Demand block `i` used seed `seed + i`, so replications were not independent.
8. SUMO's own seed was always 42.
9. The fixed-time baseline was the untuned default program written by `netconvert`.
10. Waiting time left out the insertion delay and only counted completed trips.

The forecasting study had its own problems: test data were the last minutes of the training
simulations, the scenario name was a model input, and nothing was selected on validation data.

The rebuilt study answers these with one simulation loop shared by training and evaluation (with a
test that compares the two), a signal state machine that writes every state itself (with a test
that SUMO displays exactly that state), independent demand seeds and tuned baselines.

## 4. Environment

**Network.** OpenStreetMap extract converted with `netconvert`: 261 edges, 150 junctions, 14 traffic
lights ([simulation/README.md](../simulation/README.md)). Ten lights have two or three green phases
and are controlled. The other four have a single green and keep their imported 90 s program under
every controller.

![Controlled junctions](../experiments/control/figures/map.png)

**Signals.** Minimum green 10 s, then 3 s yellow and 1 s all-red, the same rules for the tuned
baselines and the learned controllers. Max-pressure, DQN and PPO decide every 5 s, so their shortest
green is 11 s. SUMO's actuated control can react every second. Teleporting is disabled.

**Episode.** 3600 s of demand, then the simulation runs until the network is empty, at most 7200 s.
The controller stays in charge until the end.

**Main metric.** `waiting_time`: halted time plus insertion delay, averaged over every vehicle due in
the episode. Vehicles that never finish or never get in are included.

**Gridlock.** An episode that ends with vehicles still in the network or waiting to enter.

**Test scenarios.**

| Scenario | One departure every | Vehicles | In the training range |
|---|---|---:|---|
| `low` | 10 s | 360 | yes |
| `normal` | 5 s | 720 | yes |
| `peak` | 2 s | 1800 | yes |
| `variable` | 10 s, 2 s, 10 s (20 min each) | 840 | yes |
| `incident` | `normal` with an edge closed from 1200 to 1800 s | 720 | no |
| `surge` | 1.5 s | 2400 | no |
| `directional` | 3 s, most trips eastwards | 1200 | no |

## 5. Method

### 5.1 Baselines

Each was tuned on `low`, `normal`, `peak` and `variable` with three development demand seeds; the
whole grid is in [tuning.csv](../experiments/control/tuning.csv).

| Baseline | Configuration | Development waiting time |
|---|---|---:|
| Max-pressure | switch to the phase with most pressure; moving vehicles weigh half a halted one; maximum red 45 s | 9.0 s |
| Actuated (SUMO) | max gap 3 s, maximum green 60 s | 13.3 s |
| Fixed time | common 42 s cycle, offsets not optimised | 22.1 s |
| Imported plan | 90 s cycle, not tuned, does not follow the signal rules above | 31.5 s |

The imported plan is shown for reference only. SUMO's default actuated detectors are used; custom
upstream detectors did not improve on development demand.

### 5.2 Learned controllers

- **DQN.** One network shared by the ten junctions scores each phase: a 7-64-64 encoder, the mean of
  the junction's phases as context, and a 64-1 head (12,993 parameters). Double DQN (van Hasselt et
  al., 2016), gamma 0.98, Adam 5e-4, batch 256, buffer of 200,000, Polyak 0.005, Huber loss,
  epsilon from 1 to 0.05 over the first 30 % of decisions.
- **Observation per phase:** halted vehicles, halted with priority green, vehicles, accumulated
  waiting time, occupancy of the exits, whether it is the current phase, and seconds of green or
  since the last green.
- **Reward:** minus the halted vehicles on the junction's approaches. It is a proxy for the metric,
  which also counts other lanes and vehicles that cannot get in.
- **Training:** 200 one-hour episodes per seed, five seeds, with departure periods drawn
  log-uniformly in [2, 12] s. The checkpoint with the lowest waiting time on eight development
  episodes is kept.
- **PPO** (Schulman et al., 2017): one agent for all junctions (stable-baselines3), the architecture
  of v1 on the corrected environment, three seeds.

Everything ran on a 4-core laptop CPU, without a GPU.

## 6. Protocol

The protocol was committed (`2d10205`) before any test demand was generated, and is not registered
anywhere else: the local git history is the only evidence of the order, without an external
timestamp. Commit messages were edited afterwards, which changed the hashes; file contents, order and dates did not change.

- **Primary comparison:** DQN against max-pressure, chosen as the best baseline on development
  demand. Change of waiting time per demand seed and scenario, averaged over the 20 test seeds and 7
  scenarios with equal weight.
- **Interval:** 95 % percentile bootstrap (10,000 resamples) over training seeds and demand seeds.
- **Decision:** "better" or "worse" only if the interval excludes zero. "No evidence of a
  difference" does not mean equivalence.
- **Per scenario:** two-sided paired Wilcoxon tests with Holm's correction.
- **Size:** 2100 episodes, no seed or episode excluded.

## 7. Results of the test

Source: [results.csv](../experiments/control/results.csv) and
[tables/](../experiments/control/tables/).

| DQN against | Role | Change of waiting time | 95 % CI | Verdict |
|---|---|---:|---:|---|
| Max-pressure | primary | +84.2 % | -13.0 to +329.5 % | no evidence of a difference |
| Actuated | secondary | +31.6 % | -34.5 to +175.6 % | no evidence of a difference |
| Fixed time | secondary | -18.7 % | -57.8 to +64.3 % | no evidence of a difference |
| Imported plan | outside the rules | -38.8 % | -70.2 to +18.7 % | no evidence of a difference |

Mean waiting time in seconds, and the DQN against max-pressure:

| Scenario | DQN | Max-pressure | Actuated | Fixed | DQN vs max-pressure (95 % CI) |
|---|---:|---:|---:|---:|---|
| `low` | 2.7 | 4.0 | 11.2 | 19.7 | -31.1 % (-34.9 to -27.2) |
| `normal` | 4.7 | 6.7 | 11.9 | 20.2 | -29.3 % (-31.0 to -27.5) |
| `peak` | 11.9 | 14.3 | 16.1 | 25.2 | -16.3 % (-17.8 to -14.7) |
| `variable` | 9.1 | 11.2 | 14.6 | 23.5 | -18.1 % (-19.6 to -16.4) |
| `incident` | 42.2 | 6.9 | 12.2 | 20.8 | +500 % (-30 to +2328) |
| `surge` | 153.0 | 44.9 | 50.3 | 75.2 | +207 % (+28 to +497), worse |
| `directional` | 9.2 | 12.0 | 14.7 | 22.5 | -23.8 % (-25.3 to -22.3) |

![Waiting time per scenario in the test](../experiments/control/figures/scenarios.png)

The DQN gridlocked in 14 of 100 `surge` episodes, with all five training seeds, and in 2 of 100
`incident` episodes. Max-pressure and actuated control had no gridlock in 20 episodes per scenario;
fixed time had one in `surge`. In `incident` the Wilcoxon test says that on most demand seeds the DQN
waits less (corrected p = 0.001), while the mean, driven by the gridlocks, does not.

![Paired differences](../experiments/control/figures/paired.png)

**Training seeds.** Against max-pressure the five runs gave +187 %, +190 %, +29 %, -18 % and +32 %.
Only the fourth has an interval that excludes zero. Five seeds are few.

![Training curves](../experiments/control/figures/curves.png)

The curves show validation episodes within the training range. They gave only isolated warnings (for
example, seed 0 left 84 vehicles unfinished at episode 50), which the selected checkpoints did not
show.

### 7.1 Ablations and PPO

Three seeds each, on 10 of the test demand seeds, against the DQN:

| Variant | Change of waiting time | 95 % CI | Verdict |
|---|---:|---:|---|
| Pressure reward instead of queue reward | +37.4 % | -1.6 to +243.6 % | no evidence of a difference |
| Trained on `normal` demand only | +30.8 % | -2.2 to +482.6 % | no evidence of a difference |
| Junction totals instead of per-phase features | +75.4 % | +67.2 to +86.8 % | worse |

Removing the per-phase detail, the fault of the v1 observation, makes the controller clearly worse.
The other two intervals are too wide to conclude anything.

Central PPO against max-pressure: +531 % (+149 to +1283 %), worse; against actuated: +293 % (+44 to
+753 %), worse; against fixed time: +144 % (-12 to +431 %). PPO differs from the DQN in algorithm,
action space, parameter sharing and use of data at once, so this says nothing about which of them
matters.

## 8. After the test: diagnosis and confirmation

Everything in this section was decided after seeing the test. The test files were not touched. The
full plan is the addendum of [docs/protocol.md](../docs/protocol.md).

### 8.1 Diagnosis (development demand only)

| `surge`, development seeds | Episodes | Gridlocked | Started at a signalised junction | Started in the unsignalised loop |
|---|---:|---:|---:|---:|
| DQN (5 training seeds x 40) | 200 | 24 | 18 | 6 |
| DQN with maximum red | 200 | 11 | 0 | 11 |
| Max-pressure | 100 | 5 | 0 | 5 |

There are two different failures:

1. **The DQN never ends a red.** Unlike max-pressure it had no maximum red. It can hold a green whose
   exit is blocked while the queue that has to move first stays at red. The observation saturates
   and stops changing, and so does the greedy action.
2. **The network locks by itself** at three unsignalised junctions some 40 m apart, about 200 m or
   more from any controlled one. It happens under max-pressure too.

The diagnosis also found a bug: the exit occupancy the DQN observes is 100 times smaller than
intended, because SUMO returns a fraction where its documentation says a percentage.

### 8.2 Corrections and plan

| Controller | Observation bug | Maximum red (45 s) | Weights |
|---|---|---|---|
| `dqn` | present | no | those of the test |
| `dqn_max_red` | present | yes | those of the test |
| `dqn_occfix` | fixed | no | retrained, 5 seeds |
| `dqn_occfix_max_red` | fixed | yes | those of `dqn_occfix` |

The 45 s are those of the max-pressure baseline, not tuned for the DQN. The confirmation ran the
four controllers, max-pressure, actuated and fixed time on seven scenarios and demand seeds
30000-30049: 8050 episodes, once. The primary controller, `dqn_occfix_max_red`, was chosen before it
was trained.

The plan changed twice before being run, both times after the test:

| Version (commit) | Primary comparison |
|---|---|
| 1 (`675c9d5`) | `dqn_max_red` against max-pressure, seven scenarios, estimator of the test |
| 2 (`cd2b132`) | `dqn_occfix_max_red` against max-pressure, without `surge`, estimator of the test |
| 3 (`4e9c12c`) | `dqn_occfix_max_red` against max-pressure, seven scenarios, **geometric mean** |

Why the estimator changed: the original one averages one ratio per demand seed. A gridlock of the
controller raises that ratio without limit, while a gridlock of the reference lowers it by 100 % at
most. Two *identical* controllers, both resampled from the max-pressure `surge` episodes of development, differ by
+264 % on average under it, and by +1 % under the geometric mean
([scripts/check_addendum.py](../scripts/check_addendum.py)).

Two warnings, written into the plan before the run:

- The geometric mean **gives little weight to rare gridlocks**, so it must be read with the gridlock
  rate.
- It **favours the learned controller** more than the original estimator. It does not reinterpret
  the +84 % of the test, which stands.

### 8.3 Confirmation

Source: [confirmation.csv](../experiments/control/confirmation.csv) and
[confirmation_tables/](../experiments/control/confirmation_tables/).

**Primary:** `dqn_occfix_max_red` against max-pressure, **-15.3 %** (95 % CI -17.7 to -12.3 %),
better. Gridlocked episodes: 14 of 1750 against 1 of 350 (+0.5 points, CI -0.4 to +1.5); in `surge`,
13 of 250 against 1 of 50 (+3.2 points, CI -2.8 to +9.6). Neither difference in rates is
established, and neither is their equality.

The same pair over seven scenarios with the estimator of the test gives +5.8 % (-15.1 to +72.1 %),
and with the ratio of mean waiting times +3.6 % (-19.8 to +70.9 %).

![Confirmation](../experiments/control/figures/confirmation.png)

Mean waiting time in seconds. The change is a geometric mean, so in `incident` and `surge`, where
gridlocks occurred, it can be negative although the arithmetic mean of the DQN is higher:

| Scenario | DQN confirmed | Max-pressure | Actuated | Fixed | DQN vs max-pressure, geometric (95 % CI) |
|---|---:|---:|---:|---:|---|
| `low` | 3.1 | 4.0 | 11.4 | 19.8 | -22.1 % (-24.1 to -20.1) |
| `normal` | 5.3 | 6.7 | 12.0 | 20.7 | -20.3 % (-21.4 to -19.2) |
| `peak` | 12.6 | 14.4 | 15.9 | 25.0 | -12.5 % (-13.5 to -11.7) |
| `variable` | 9.7 | 11.2 | 14.5 | 23.5 | -13.8 % (-15.1 to -12.3) |
| `incident` | 11.8 | 7.0 | 12.3 | 21.1 | -18.0 % (-21.0 to -8.6) |
| `surge` | 83.5 | 59.0 | 44.2 | 57.4 | -3.1 % (-18.7 to +17.1) |
| `directional` | 9.9 | 11.8 | 14.6 | 22.4 | -16.0 % (-17.2 to -14.9) |

In `surge`, the actuated controller has the lowest mean. The 95th percentile of the waiting time of
the DQN is below that of max-pressure in five scenarios and above it in `incident` and `surge`.

**Secondary comparisons**, corrected together with Holm (intervals are not corrected):

| | Comparison | Scenarios | Estimate (95 % CI) | Corrected p | Verdict |
|---|---|---|---|---:|---|
| S1 | confirmed DQN vs max-pressure, waiting | without `surge` | -2.5 % (-17.8 to +70.9) | 1.00 | no evidence |
| S2 | `dqn_max_red` vs max-pressure, waiting | without `surge` | -16.8 % (-17.4 to -16.2) | 0.002 | better |
| S3 | confirmed DQN vs `dqn_max_red`, waiting | without `surge` | +18.0 % (-1.0 to +110.1) | 1.00 | no evidence |
| S4 | confirmed DQN vs actuated, waiting | without `surge` | -36.3 % (-45.1 to +5.9) | 0.25 | no evidence |
| S5 | confirmed DQN vs fixed, waiting | without `surge` | -61.2 % (-66.2 to -37.6) | 0.008 | better |
| S6 | `dqn_max_red` vs `dqn`, junction gridlocks | `surge` | -7.6 points (-15.6 to -1.6) | 0.046 | better |
| S7 | `dqn_occfix` vs `dqn`, junction gridlocks | `surge` | +0.4 points (-10.0 to +10.8) | 1.00 | no evidence |
| S8 | confirmed DQN vs `dqn_occfix`, junction gridlocks | `surge` | -8.0 points (-16.8 to -2.0) | 0.014 | better |

The plan expected S1 and S4 to be "better", and they are not. The upper bound of S1 comes from one
episode, the only junction gridlock of the confirmed controller (`incident`, demand seed 30007),
which the estimator of the test weighs heavily.

**What the two corrections did.**

- The maximum red, on unchanged weights, removed the junction gridlocks in `surge` (S6: 19 of 250
  to 0). It costs waiting time where nothing was wrong: `dqn_max_red` waits 10.3 % longer than `dqn`
  without `surge` (descriptive, CI 9.0 to 11.8 %).
- Correcting the occupancy **did not help**: `dqn_occfix` still gridlocked (20 of 250 `surge`
  episodes at junctions, and one in `peak`).
- Without any safeguard the DQN scores -19.5 % on the geometric mean, *better* than the primary
  result, with 30 gridlocks in 1750 episodes. This is why the geometric mean alone does not
  identify a better controller.

- The confirmed controller does not beat the simpler fix (descriptive, not a preregistered choice):
  `dqn_max_red`, without retraining, scores -15.7 % on the geometric mean, with 7 of 250 `surge`
  gridlocks against 13 and none in `incident`.
- The one `incident` gridlock of the confirmed controller did not occur with the same weights without
  the maximum red (`dqn_occfix`) on that demand. One case does not establish the cause.

All five training seeds of the confirmed controller are between -11.7 % and -16.6 % against
max-pressure.

## 9. Queue forecasting (secondary)

A separate study predicts the queue at each light 5 to 15 minutes ahead
([experiments/prediction/](../experiments/prediction/README.md)), split by demand seed. An LSTM has
a test MAE of 0.273, 0.278 and 0.272 vehicles at 5, 10 and 15 minutes, against 0.355, 0.347 and
0.347 for the best naive forecast; tree models are close to the LSTM. It is not connected to the
controllers.

## 10. Limitations

- **Not calibrated.** Demand is synthetic (`randomTrips`), and the OSM network, lanes and signals
  have not been validated against the real streets. No claim about Girona follows from these results.
- **One small network**, ten controlled junctions, passenger cars only: no pedestrians, buses or
  emergency vehicles.
- **The confirmation is not a pre-registration of the original question.** Its plan, controller and
  estimator were chosen after the test, and `surge` and `incident` had motivated the corrections.
- **Gridlocks remain.** A controller with this failure rate under high demand could not be deployed.
- The loop of unsignalised junctions that locks by itself is a property of this network model.
- Five training seeds for the DQN, three for the variants; 20 test demand seeds.
- Baselines are tuned but not exhaustively: no offset optimisation for fixed time, default detectors
  for actuated control.
- The DQN observes simulator truth (every vehicle on a lane); real detectors would be noisier.

**Future work:** calibration with counts, a controller that coordinates neighbouring junctions,
noisy sensors, a second network.

## 11. Reproducibility

Code, network, configurations, demand hashes, trained weights and per-episode results are in the
repository. Commands are in the [main README](../README.md#reproduce).

| Claim | Source |
|---|---|
| Test tables | `scripts/analyze.py` from `results.csv` |
| Confirmation tables | `scripts/confirm.py --analyze-only` from `confirmation.csv` |
| Diagnosis figures | `scripts/check_addendum.py` from `experiments/control/diagnosis/` |
| Baseline grid | `experiments/control/tuning.csv` |
| Forecasting | `experiments/prediction/metrics.csv` |

## References

- Alegre, L. N. (2019). *SUMO-RL*. https://github.com/LucasAlegre/sumo-rl
- Alvarez Lopez, P., Behrisch, M., Bieker-Walz, L., Erdmann, J., et al. (2018). Microscopic traffic
  simulation using SUMO. *21st International Conference on Intelligent Transportation Systems*,
  2575-2582. https://doi.org/10.1109/ITSC.2018.8569938
- Chen, C., Wei, H., Xu, N., Zheng, G., Yang, M., Xiong, Y., Xu, K., Li, Z. (2020). Toward a thousand
  lights: decentralized deep reinforcement learning for large-scale traffic signal control. *AAAI*,
  34, 3414-3421. https://doi.org/10.1609/aaai.v34i04.5744
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., Klimov, O. (2017). Proximal policy
  optimization algorithms. https://arxiv.org/abs/1707.06347
- van Hasselt, H., Guez, A., Silver, D. (2016). Deep reinforcement learning with double Q-learning.
  *AAAI*, 30. https://doi.org/10.1609/aaai.v30i1.10295
- Varaiya, P. (2013). Max pressure control of a network of signalized intersections.
  *Transportation Research Part C*, 36, 177-195. https://doi.org/10.1016/j.trc.2013.08.014
- Wei, H., Chen, C., Zheng, G., Wu, K., Gayah, V., Xu, K., Li, Z. (2019). PressLight: learning max
  pressure control to coordinate traffic signals in arterial network. *KDD*, 1290-1298.
  https://doi.org/10.1145/3292500.3330949
- Zheng, G., Xiong, Y., Zang, X., Feng, J., Wei, H., Zhang, H., Li, Y., Xu, K., Li, Z. (2019).
  Learning phase competition for traffic signal control. *CIKM*, 1963-1972.
  https://doi.org/10.1145/3357384.3357900

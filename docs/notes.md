# Decisions to carry into the protocol and the report

## Signals and observation

- **Short approaches.** `netconvert` leaves lanes of 0.2 to 6 m at some stop lines, so the queue
  forms further back. Every signalised lane is extended to 50 m with the edges (and junction-internal
  lanes) behind it, without crossing a traffic light. Links that are green in every phase of a
  controlled junction are crossed, because nothing stops there.
- **Fixed-time baselines.** "Default" is the plan imported with the network (`program=None`, 90 s
  cycle). "Tuned" gives the ten controlled junctions one common cycle with offset 0, green time
  shared like the imported greens. Offsets are not optimised. The four uncontrolled lights keep
  their 90 s cycle, so they only stay in step when the tuned cycle is 90 s.
- **Actuated detectors.** SUMO places its own detectors; on the four lanes shorter than 7 m they
  cannot sit upstream. Custom upstream detectors were tried (development seeds 15000-15002, `low`,
  `normal`, `peak`, `variable`) and did not improve mean waiting time: from +0.2% to +6.3% worse on
  average, depending on the placement. They were not added. State this limitation.

## Metrics and reward

- The network-wide halted vehicles, summed over time, equal the total waiting time. The reward only
  sees the controlled approaches, which held 79% to 99% of that total (development seed 15000;
  lowest for actuated control at `peak`). Call the reward a proxy, not the metric.
- In `incident` the closed edge dominates `waiting_max`. Do not use it there as a fairness measure.

## Demand

- Edges shorter than 7.5 m (a vehicle plus its minimum gap) are not used as origins: departures
  there were inserted on top of each other and teleported.
- The queue-forecasting data set in `data/processed/` was collected with the demand generator of
  tag `v1.0`. The current generator produces different vehicles for the same seed.
- `surge` uses a 1.5 s period. At 1.2 s the imported plan and max-pressure left the network far from
  empty after 7200 s (development seeds 15000-15002); at 1.5 s every baseline tried completed at
  least 95% of the trips. The rule was applied to all baselines, not only to fixed time.
- `directional` keeps angle factor 5: its dominant origin quadrant (south-west) holds 43.6% of the
  trips. A factor of 20 gives 43.5%, because `randomTrips` weights edges by the angle difference
  times the factor, so large factors barely change the proportions.
- Test demand is not generated yet. Generate it after the protocol commit with
  `python scripts/prepare_routes.py --splits test`.

## Baseline tuning (development seeds 15000-15002; `low`, `normal`, `peak`, `variable`)

- Mean waiting time of the winners: max-pressure 9.0 s, actuated 13.3 s, fixed 22.1 s. The imported
  plan gives 31.5 s. Max-pressure is therefore the primary baseline.
- Max-pressure: theta 0, moving vehicles weigh half a halted one, maximum red 45 s. The maximum red
  only forces phases that have vehicles (forcing empty ones too was clearly worse in a spike).
- Actuated: max gap 3 s, maximum green 60 s. Gaps 4 to 8 s are worse.
- Fixed time: 42 s, the shortest cycle possible with three phases and a 10 s minimum green.
- Without a maximum red, max-pressure with theta of 1 or 2 starves movements (waits over an hour and
  unfinished vehicles). The full grid is in `experiments/control/tuning.csv`.
- `fixed_default` is the program imported with the network and does not follow the common signal
  rules: no 1 s all-red after each green (some plans have a single 1 s one per cycle), and one green
  of 6 s, under the 10 s minimum. It is a reference point, not a like-for-like baseline.

## Demand independence

- Scenarios sharing a seed draw independent demand: the scenario name enters the block seeds.
  `incident` is the exception on purpose: it is `normal` demand with a closure, the same file.
- Ablation A2 (`dqn_normal`) trains on 120 routes of `normal`, as many as the mixed demand.

## Learning

- DQN settings are those of the plan. PPO keeps the stable-baselines3 defaults except gamma 0.98,
  learning rate 3e-4, one update per episode (720 decisions) and batches of 240.
- Checkpoints are chosen on 8 development routes (`low`, `normal`, `peak`, `variable`; seeds 15000
  and 15001), which also served to tune the baselines. Only the test seeds give unbiased figures.
- `eval_every` is 25 episodes, plus an evaluation after the last one.

## Timing and budget (i5-10300H, 4 cores, 4 processes at once, `scripts/benchmark.py --learning`)

- Training episode with DQN updates: 14.0 s on average (12.6 to 16.5). Evaluation episode: 4.1 s.
  Peak memory per process: 330 MB, flat over 120 reset/close cycles.
- 17 runs x 200 episodes = 3.3 h, plus 17 x 64 validation episodes = 0.3 h: about 3.6 h on an idle
  machine, below the 4 h limit, so the number of episodes is not reduced. PPO runs are cheaper, but
  while its policy gridlocks the network each of its validation episodes takes far longer.
- Final evaluation: 2100 episodes, about 35 min; longer if some controller gridlocks (up to 7200
  simulated seconds per episode).

## Pilot (DQN, seed 0, 60 episodes, `experiments/control/pilot/`)

The gate (beat tuned fixed time) was passed without changing any hyperparameter. It ran before the
demand seeds became independent and before max-pressure was tuned further, so its curve is not
comparable with the matrix. Its checkpoint on the current validation routes: DQN 7.45 s,
max-pressure 9.15 s, actuated 13.4 s, fixed 22.2 s, imported plan 31.5 s. These are development
routes: not a result to report.

Measured with the earlier demand, on the validation routes of that time:

- Untrained DQN networks (seeds 0-5) range from 24 s to 4640 s, some with a gridlocked network; the
  pilot's seed 0 gives 1414 s before training, so what the pilot reached was learned. Some random
  networks already behave like a rough queue-serving rule, so training seeds matter.
- PPO was checked for 40 episodes (seed 0): mean reward went from -0.085 to about -0.03 and the
  waiting time of its greedy policy from 4564 s (2 episodes) to 136 s. It learns far more slowly.

## Collapses of the DQN (after the test; development seeds 15000-15099 only)

Conclusions and rates are in the addendum of `docs/protocol.md`. What was tried and ruled out:

- **Which junctions.** The locks caused by the DQN start at `cluster_482350926_...` (two 21 m links
  to the single-green light `cluster_771987417_...`) or, upstream of it, at
  `cluster_368825355_...`. The closed edge of `incident` leaves the first one, and the only
  `incident` collapse reproduced (training seed 3, demand 15069) starts there.
- **Is the gridlock inevitable?** Not when it starts at a junction: on the 13 `surge` episodes that
  collapsed with seeds 15000-15019, a 45 s maximum red avoids 12 (the other one locks in the
  unsignalised loop), and 5 % of random actions also avoid 12. It is irreversible once formed:
  max-pressure taking over at 5000 s emptied the network in 3 of the 13 by 10800 s.
- **Is a full exit the reason not to serve the red phase?** No: it is the held green that is
  blocked. One minute into the 10 locks that start at a junction (seeds 15000-15019), the held
  green had a full exit in 8, and in 9 the red phase of `cluster_482350926_...` had a lane with a
  free one. Once frozen, 53 of the 62 held greens with a queue had nowhere to discharge.
- **Unsignalised loop.** Junctions 772003111, 772112529 and 772151883. Removing it from the study
  would mean changing the network, and every result with it.
- **Unit of the downstream occupancy.** `lane.getLastStepOccupancy` returns a fraction (0.68 for a
  66 m lane with nine vehicles), not the percentage in its documentation, so the feature is divided
  by 100 twice. The observations `per_phase` and `aggregated` keep the error, for the weights
  trained with them; `per_phase_occfix` (variant `dqn_occfix`) corrects it. Max-pressure uses
  vehicle counts and is not affected.
- Demand seeds 15003-15099 are not in `experiments/control/routes.csv`; the generator recreates
  them from the seed. In `diagnosis/episodes.csv` the lock columns are the second at which the
  first vehicle of each place stopped for good. `diagnosis/max_red_sweep.csv` uses 15000-15002.

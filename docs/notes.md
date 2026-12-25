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

- Mean waiting time of the winners: max-pressure (theta 0, halted vehicles) 11.3 s, actuated
  (max gap 4 s, max duration 60 s) 13.7 s, fixed (42 s cycle) 22.4 s. The imported plan gives 31.8 s.
- The fixed-time winner is the shortest cycle possible with three phases and a 10 s minimum green,
  and the actuated winner sits at the largest max gap tried (max gap 3 and 4 differ by 0.03 s).
- Max-pressure with theta of 1 or 2, or counting all vehicles, starves movements: with theta above 0
  single vehicles wait over an hour and some never finish. The winner does not (longest wait 104 s).
  The full grid, with `unfinished` and `waiting_max`, is in `experiments/control/tuning.csv`. No
  maximum green was added.

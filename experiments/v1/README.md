# v1 results (archived, traffic-control numbers are not valid)

This folder keeps the first version of the study. The code that produced it is at the git tag
`v1.0` (`git checkout v1.0`).

**Do not quote the controller comparison in [rl/](rl/), [evaluation/](evaluation/),
[baseline/](baseline/) or [report.md](report.md).** The errors below affect those numbers.

## Errata

Signal control:

1. The agents were trained and evaluated on different signal programs. Training used a temporary
   copy of the network in which green phases lasted 3605 s; evaluation used the original network,
   whose programs kept advancing on their own, so the displayed phase often differed from the
   commanded one.
2. In that training network the four single-green traffic lights never turned red, while the
   fixed-time baseline did.
3. During evaluation, transition seconds were simulated inside the controller callback and left out
   of the queue samples and teleport counts. After 3600 s transitions received no simulation time.
4. The observation summed all lanes of a junction, so the agent could not tell which direction had
   the queue.
5. On three-phase junctions, skipping a phase displayed the yellow of the skipped phase.
6. The time limit was reported as termination instead of truncation.
7. Demand block `i` used seed `seed + i`, so replications were not independent.
8. SUMO's own seed was always 42.
9. The fixed-time baseline was the untuned default program written by `netconvert`.
10. Waiting time left out the insertion delay and only counted completed trips.

Forecasting: the test data were the last minutes of the same simulations used for training, the
scenario label was a model input, no model was selected on validation data and the LSTM was trained
with a single seed. Those scores were replaced by the ones in [../prediction/](../prediction/).

The current study is described in [the report](../../report/README.md).

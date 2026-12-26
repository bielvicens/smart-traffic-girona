# Learned traffic-light control in a SUMO simulation of Girona

Can reinforcement learning beat well tuned classical signal control at ten junctions of central
Girona? The simulation is built from OpenStreetMap data with synthetic demand; it is **not
calibrated** against the real city.

**Result.** In a test whose protocol was committed in advance, a shared Double DQN showed no
evidence of a difference from max-pressure control (+84 % waiting time, 95 % CI -13 to +329 %): it
waited less in five of seven scenarios, but some episodes gridlocked. In a second run on new demand,
planned *after* the test with an estimator more favourable to the learned controller, the corrected
DQN (45 s maximum red) waited **15.3 % less** (95 % CI 12.3 to 17.7 %).

Read that figure together with these:

- It still gridlocked in **13 of 250** very-high-demand (`surge`) episodes against 1 of 50 for
  max-pressure, all starting at unsignalised junctions.
- It also gridlocked once at a signalised junction during a road closure (`incident`). The same
  weights without the maximum red did not on that demand; one case does not establish the cause.
- Leaving `surge` out and using the original estimator, there is no evidence of a difference
  (-2.5 %, 95 % CI -17.8 to +70.9 %).

![Fixed time, max-pressure and DQN on the same demand](experiments/control/figures/demo.gif)

*One minute of the `peak` scenario on a development demand seed: tuned fixed time, max-pressure and
the first training run of the corrected DQN. An illustration, not a result.*

## Confirmation results

Mean waiting time in seconds on 50 new demand seeds. The last column is the geometric mean of the
change, so it can be negative where rare gridlocks make the arithmetic mean of the DQN higher.

| Scenario | DQN | Max-pressure | Actuated | Fixed time | DQN vs max-pressure |
|---|---:|---:|---:|---:|---:|
| `low` | **3.1** | 4.0 | 11.4 | 19.8 | -22.1 % |
| `normal` | **5.3** | 6.7 | 12.0 | 20.7 | -20.3 % |
| `peak` | **12.6** | 14.4 | 15.9 | 25.0 | -12.5 % |
| `variable` | **9.7** | 11.2 | 14.5 | 23.5 | -13.8 % |
| `incident` (road closure) | 11.8 | **7.0** | 12.3 | 21.1 | -18.0 % |
| `surge` (above training demand) | 83.5 | 59.0 | **44.2** | 57.4 | -3.1 %, no clear difference |
| `directional` (mostly eastwards) | **9.9** | 11.8 | 14.6 | 22.4 | -16.0 % |

![Change against max-pressure and gridlocks](experiments/control/figures/confirmation.png)

## How the project went

1. **Version 1 was invalid.** Agents were trained and evaluated on different signal programs, and
   the observation could not tell which direction had the queue. Its figures are
   [archived with the errata](experiments/v1/README.md).
2. **Rebuilt and tested against a protocol committed in advance**: one simulation loop for training
   and evaluation, tuned baselines, five training seeds, bootstrap intervals.
3. **Diagnosed the gridlocks** on development demand: the DQN could hold a red for ever, and three
   unsignalised junctions lock each other. Then a confirmation on fresh demand.
4. **The maximum red** removed the gridlocks that start at signals under the highest demand, at
   about 10 % more waiting elsewhere, although one new signal gridlock appeared in the road closure
   scenario. Fixing a bug in one observation feature did not remove the gridlocks.

Method, all results, ablations and limitations: **[report/README.md](report/README.md)**.
Protocol and its post-test addendum: [docs/protocol.md](docs/protocol.md).

## Reproduce

Python 3.11. The pip packages include libsumo 1.27.1; generating demand also needs the SUMO tools.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pip install eclipse-sumo==1.27.1
$env:SUMO_HOME = python -c "import sumo; print(sumo.SUMO_HOME)"
pytest
```

Tables from the versioned episode results (no simulation):

```powershell
python scripts/analyze.py                  # test
python scripts/confirm.py --analyze-only   # confirmation
python scripts/check_addendum.py           # diagnosis figures
python scripts/make_figures.py             # figures and GIF (simulates a few minutes)
```

From scratch, into a new folder `runs/` so that the versioned results stay as they are (hours of
CPU, every step can be stopped and resumed):

```powershell
python scripts/run_matrix.py --out runs
python scripts/evaluate.py --control-dir runs
python scripts/analyze.py --results runs/results.csv --out runs/tables
python scripts/run_matrix.py --runs occfix --out runs
python scripts/confirm.py --control-dir runs --out-dir runs
```

The tuned baselines are read from `configs/control.json`; `scripts/tune_baselines.py` repeats the
tuning and rewrites that file.

## Layout

| Path | Content |
|---|---|
| `src/girona_traffic/` | environment, signal state machine, controllers, DQN, PPO, statistics, forecasting |
| `scripts/` | command-line entry points |
| `configs/` | scenarios and tuned baselines |
| `experiments/control/` | per-episode results, weights, tables, figures |
| `experiments/prediction/` | secondary study: [queue forecasting](experiments/prediction/README.md) |
| `experiments/v1/` | the invalid first version |
| `simulation/` | [the SUMO network](simulation/README.md) |
| `tests/` | unit and integration tests |

## Limitations

Synthetic, uncalibrated demand; one small network; passenger cars only; the DQN sees every vehicle
on a lane; five training seeds. The confirmation was planned after the test. A controller that can
gridlock is not deployable.

## Use of AI

An AI assistant was used throughout the rebuild of this project, including to implement the code,
run the experiments, draft the report, carry out independent reviews and automate the Git and
GitHub workflow. I set the goals and made the scope decisions, including diagnosing the gridlocks
and confirming the fix on new demand.

## Licence

Code under the [MIT License](LICENSE). The road network derives from OpenStreetMap data,
© OpenStreetMap contributors, under the ODbL.

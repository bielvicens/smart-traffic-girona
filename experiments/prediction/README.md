# Queue-length forecasting (secondary study)

Forecast the average queue at each of the 14 traffic lights 5, 10 and 15 minutes ahead from the
last five one-minute observations (queue, vehicles, mean speed, throughput, signal phase). It is
separate from signal control: the controllers decide every 5 s from the queue they can see, and no
forecast is fed to them.

## Data

[`data/processed/traffic_observations.csv`](../../data/processed/traffic_observations.csv), collected
with the demand generator of the tag `v1.0` under the signal programs imported with the network.
The current generator produces different vehicles for the same seed, so the file is used as it is
and not regenerated.

- Scenarios `low`, `normal`, `peak`, `incident`; demand seeds 42-46; 60 samples per run and light.
- Split by demand seed, so by whole simulations: 42-44 train, 45 validation, 46 test.
- `variable` is left out. The old generator seeded its second and third blocks with `seed + 1` and
  `seed + 2`, so its runs share trips with runs of other partitions.
- Inputs besides the five observations: the light, and the position of the target time in a 180 s
  pattern (90 s signal cycle sampled every 60 s). The scenario name is not an input.

## Test MAE (vehicles), demand seed 46

| Model | 5 min | 10 min | 15 min |
|---|---:|---:|---:|
| LSTM, mean of 3 training seeds | 0.273 | 0.278 | 0.272 |
| XGBoost | 0.278 | 0.279 | 0.282 |
| Random Forest | 0.280 | 0.281 | 0.282 |
| Last value at the same cycle position | 0.355 | 0.347 | 0.347 |
| Historical mean per light | 0.382 | 0.380 | 0.381 |
| Last value | 0.425 | 0.420 | 0.347 |

All metrics, validation included, are in [metrics.csv](metrics.csv). The LSTM has the lowest
validation MAE at every horizon. Its margin over the tree models is small, there is one validation
and one test seed, and no interval is reported, so no ranking among the learned models is claimed.

![Test MAE by horizon](model_comparison.png)

"Last value" is much better at 15 minutes than at 5 or 10 because 15 minutes is a multiple of 180 s
and the others are not. The baseline that reads the last value at the same cycle position removes
that artefact.

## Reproduce

```powershell
python -m girona_traffic.prediction.train_tree    # baselines, Random Forest, XGBoost
python -m girona_traffic.prediction.train_lstm    # 3 seeds, early stopping on validation
python -m girona_traffic.prediction.evaluate      # metrics.csv and the figure
```

`predictions.csv` is written by the first two commands and is not versioned.

## Limits

One network, synthetic demand, four scenarios that are all also seen in training, fixed tree
hyperparameters.

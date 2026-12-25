| role | measure | scenarios | treatment | reference | estimate | low | high | p_value | p_holm | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| primary | waiting_log_ratio | all | dqn_occfix_max_red | max_pressure | -15.32 | -17.72 | -12.32 | 0.0002 | nan | better |
| descriptive | all_collapses | all | dqn_occfix_max_red | max_pressure | 0.51 | -0.40 | 1.54 | 0.27 | nan | descriptive |
| descriptive | all_collapses | surge | dqn_occfix_max_red | max_pressure | 3.20 | -2.80 | 9.60 | 0.30 | nan | descriptive |
| secondary | waiting_time | without surge | dqn_occfix_max_red | max_pressure | -2.54 | -17.79 | 70.92 | 0.55 | 1.00 | no evidence of a difference |
| secondary | waiting_time | without surge | dqn_max_red | max_pressure | -16.80 | -17.40 | -16.16 | 0.0002 | 0.0016 | better |
| secondary | waiting_time | without surge | dqn_occfix_max_red | dqn_max_red | 18.03 | -0.96 | 110.07 | 0.91 | 1.00 | no evidence of a difference |
| secondary | waiting_time | without surge | dqn_occfix_max_red | actuated | -36.28 | -45.13 | 5.86 | 0.06 | 0.25 | no evidence of a difference |
| secondary | waiting_time | without surge | dqn_occfix_max_red | fixed | -61.24 | -66.23 | -37.55 | 0.0012 | 0.0084 | better |
| secondary | junction_collapses | surge | dqn_max_red | dqn | -7.60 | -15.60 | -1.60 | 0.0092 | 0.05 | better |
| secondary | junction_collapses | surge | dqn_occfix | dqn | 0.40 | -10.00 | 10.80 | 0.96 | 1.00 | no evidence of a difference |
| secondary | junction_collapses | surge | dqn_occfix_max_red | dqn_occfix | -8.00 | -16.80 | -2.00 | 0.0024 | 0.01 | better |
| descriptive | waiting_time | all | dqn_occfix_max_red | max_pressure | 5.80 | -15.10 | 72.14 | 0.96 | nan | descriptive |
| descriptive | waiting_ratio_of_means | all | dqn_occfix_max_red | max_pressure | 3.62 | -19.80 | 70.95 | 0.90 | nan | descriptive |
| descriptive | waiting_log_ratio | all | dqn | max_pressure | -19.55 | -22.61 | -15.94 | 0.0002 | nan | descriptive |
| descriptive | waiting_log_ratio | all | dqn_max_red | max_pressure | -15.72 | -18.02 | -13.31 | 0.0002 | nan | descriptive |
| descriptive | waiting_log_ratio | all | dqn_occfix | max_pressure | -19.42 | -22.65 | -15.48 | 0.0002 | nan | descriptive |
| descriptive | waiting_time | without surge | dqn_max_red | dqn | 10.34 | 9.02 | 11.83 | 0.0002 | nan | descriptive |
| descriptive | waiting_time | without surge | dqn_occfix | dqn | 10.23 | -0.95 | 59.72 | 0.43 | nan | descriptive |
| descriptive | all_collapses | surge | dqn | max_pressure | 10.00 | 1.20 | 19.60 | 0.03 | nan | descriptive |
| descriptive | all_collapses | surge | dqn_max_red | max_pressure | 0.80 | -4.80 | 5.60 | 0.72 | nan | descriptive |
| descriptive | all_collapses | surge | dqn_occfix | max_pressure | 8.80 | 0.40 | 18.80 | 0.04 | nan | descriptive |
| descriptive | loop_collapses | surge | dqn | max_pressure | 2.40 | -3.60 | 8.00 | 0.41 | nan | descriptive |
| descriptive | loop_collapses | surge | dqn_max_red | max_pressure | 0.80 | -4.80 | 5.60 | 0.72 | nan | descriptive |
| descriptive | loop_collapses | surge | dqn_occfix | max_pressure | 0.80 | -4.80 | 5.60 | 0.72 | nan | descriptive |
| descriptive | loop_collapses | surge | dqn_occfix_max_red | max_pressure | 3.20 | -2.80 | 9.60 | 0.30 | nan | descriptive |

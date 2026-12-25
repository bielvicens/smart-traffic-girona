| variant | question | change_percent | low | high | verdict |
|---|---|---|---|---|---|
| dqn_pressure | pressure reward instead of the queue reward | 37.37 | -1.58 | 243.58 | no evidence of a difference |
| dqn_normal | training on the normal demand only | 30.82 | -2.24 | 482.59 | no evidence of a difference |
| dqn_aggregated | removing the per-phase detail from the observation | 75.43 | 67.19 | 86.85 | worse |

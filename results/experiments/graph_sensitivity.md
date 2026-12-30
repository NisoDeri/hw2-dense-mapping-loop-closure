# Pose-graph sensitivity (analysis only; the configuration was fixed without GT)

| variant | nodes | graph cost init -> final | ATE [m] | max [m] | final [m] | RPE 1 s body [m] | RPE 10 s body [m] | RPE 1 s world [m] | RPE 10 s world [m / deg] |
|---|---|---|---|---|---|---|---|---|---|
| VIO only (no loop factors) | 2912 | 0.0 -> 0.0 | 0.147 | 0.261 | 0.248 | 0.0478 | 0.265 | 0.0248 | 0.113 / 4.51 |
| final configuration | 2912 | 2504.9 -> 38.2 | 0.049 | 0.151 | 0.116 | 0.0467 | 0.259 | 0.0210 | 0.078 / 1.91 |
| odometry sigmas x0.5 | 2912 | 2504.9 -> 89.8 | 0.048 | 0.143 | 0.108 | 0.0470 | 0.262 | 0.0210 | 0.075 / 2.14 |
| odometry sigmas x2 | 2912 | 2504.9 -> 16.7 | 0.051 | 0.158 | 0.122 | 0.0465 | 0.258 | 0.0213 | 0.080 / 1.70 |
| loop sigmas x0.5 | 2912 | 5301.4 -> 66.9 | 0.051 | 0.158 | 0.122 | 0.0465 | 0.258 | 0.0213 | 0.080 / 1.70 |
| loop sigmas x2 | 2912 | 1115.9 -> 22.5 | 0.048 | 0.143 | 0.108 | 0.0470 | 0.262 | 0.0210 | 0.075 / 2.14 |
| no robust kernel (plain least squares) | 2912 | 8551.2 -> 38.2 | 0.049 | 0.151 | 0.116 | 0.0467 | 0.259 | 0.0210 | 0.078 / 1.91 |
| keyframe-only graph + rigid propagation | 201 | 2504.9 -> 38.2 | 0.049 | 0.152 | 0.116 | 0.0468 | 0.259 | 0.0211 | 0.077 / 1.90 |

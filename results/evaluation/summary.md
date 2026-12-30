# Homework 2 evaluation summary

## Pose graph (cost is NOT a ground-truth error)

Nodes 2912, factors 2977 (prior 1, odometry 2911, loop 65); verified loops 65, used 65, rejected by the optimiser 0.  
Cost of the same graph: initial 2504.90 -> final 38.25 (8 LM iterations, 0.89 s).  
Sanity run without loops: cost 1.35e-23 -> 1.18e-23, max pose change 2.8e-15 m.  
Pose corrections: mean 0.208 m, max 0.547 m, max 5.06 deg.

## Trajectories vs ground truth (one SE(3) alignment each, no scale)

| Trajectory | ATE RMSE [m] | max [m] | final [m] | orient. RMSE [deg] | RPE 1 s body [m / deg] | RPE 10 s body [m / deg] | RPE 1 s world [m / deg] | RPE 10 s world [m / deg] | coverage |
|---|---|---|---|---|---|---|---|---|---|
| VIO (HW1 Fusion EKF, incremental) | 0.147 | 0.261 | 0.248 | 6.46 | 0.0478 / 0.480 | 0.265 / 3.33 | 0.0248 / 0.966 | 0.113 / 4.51 | 98.6 % frames |
| Pose-graph optimised (offline) | 0.049 | 0.151 | 0.116 | 5.69 | 0.0467 / 0.477 | 0.259 / 3.30 | 0.0210 / 0.580 | 0.078 / 1.91 | 98.6 % frames |

## Dense maps (same depth maps, keyframes and filters; only the keyframe poses differ)

| Map | raw points | after 3 cm voxel | after outlier removal | occupied 5 cm voxels | revisit NN median [mm] | within 3 cm | ref. median [mm] | ref. within 5 cm | completeness |
|---|---|---|---|---|---|---|---|---|---|
| original | 7254442 | 1349042 | 1291468 | 380822 | 77.5 | 15.9 % | 116.0 | 23.3 % | 81.0 % |
| optimized | 7254442 | 1197004 | 1147801 | 343162 | 49.1 | 29.7 % | 82.6 | 32.8 % | 88.1 % |

# Evaluation summary

Frames: 2912, GT path length: 58.6 m  
Successful-frame rate (visual tracking): 100.00 %  
Frames with a visual EKF update: 99.97 %  
Mean ORB features / valid matches / PnP inliers: 797 / 277 / 209

| Trajectory | ATE RMSE [m] | max err [m] | final err [m] | orient. err mean [deg] | RPE 1 s trans [m] | RPE 1 s rot [deg] | RPE 5 m trans [m] |
|---|---|---|---|---|---|---|---|
| IMU-only | 1703.026 | 4552.471 | 4552.471 | 48.84 | 56.6799 | 0.470 | 489.707 |
| Vision-only | 0.147 | 0.259 | 0.244 | 5.57 | 0.0456 | 0.549 | 0.271 |
| Fusion (EKF) | 0.147 | 0.261 | 0.248 | 6.23 | 0.0479 | 0.481 | 0.276 |

Alignment: one rigid SE(3) transform per trajectory (no scale), computed after estimation.

Dead-reckoning drift (only the first pose anchored to GT):

| Trajectory | err after 1 s | 5 s | 10 s | 30 s | final | time to 1 m | time to 10 m |
|---|---|---|---|---|---|---|---|
| IMU-only | 0.015 | 0.387 | 2.912 | 78.99 | 6081.65 | 7.1 s | 14.2 s |
| Vision-only | 0.001 | 0.013 | 0.154 | 0.24 | 0.42 | nan s | nan s |
| Fusion (EKF) | 0.002 | 0.011 | 0.153 | 0.25 | 0.42 | nan s | nan s |

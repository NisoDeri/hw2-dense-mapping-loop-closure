# Depth conversion models: 5-fold CV against held-out stereo points (no GT)

| model | keyframes | median rel. depth error | mean | 90th percentile |
|---|---|---|---|---|
| affine disparity  d = a r + b (chosen) | 199 | 1.89 % | 2.25 % | 3.87 % |
| scale-only disparity  d = a r | 199 | 21.07 % | 25.84 % | 48.51 % |
| quadratic disparity  d = a r^2 + b r + c | 199 | 1.78 % | 2.02 % | 3.41 % |
| affine depth  Z = a / r + b | 199 | 3.62 % | 9.23 % | 16.00 % |
| metric-indoor network, raw [m] | 50 | 12.09 % | 14.05 % | 25.87 % |
| metric-indoor network, scale-only  Z = s D | 50 | 2.97 % | 4.88 % | 10.36 % |

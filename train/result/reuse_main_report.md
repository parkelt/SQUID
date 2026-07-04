# ef_search Recall Fit

Model:

`Recall = x^h / (lambda(N)^h + x^h)`, where `x = ef_search * rho / k` and `lambda(N)=lambda0+lambda1*log1p(N)`.

## Final Parameters

- h: 2.2370515
- lambda0: -0.64558321
- lambda1: 0.096118586
- target_recall: 0.9900
- global R2: 0.826965182940231
- global RMSE: 0.146518

## Per-N Fit Quality

| N | h_free | lambda_free | R2_free | RMSE_free | lambda_fixed | R2_fixed | RMSE_fixed |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10000 | 0.919279 | 0.141893 | 0.515864 | 0.219018 | 0.235199 | 0.392893 | 0.245261 |
| 50000 | 2.2402 | 0.409485 | 0.981661 | 0.049359 | 0.409389 | 0.981661 | 0.049360 |
| 100000 | 2.23705 | 0.450547 | 0.987327 | 0.041252 | 0.450547 | 0.987327 | 0.041252 |

## Required ef_search Examples

| N | rho | required ef_search |
|---:|---:|---:|
| 10000 | 1 | 18.70 |
| 10000 | 0.5 | 37.39 |
| 10000 | 0.2 | 93.48 |
| 10000 | 0.1 | 186.97 |
| 10000 | 0.05 | 373.94 |
| 10000 | 0.02 | 934.85 |
| 50000 | 1 | 30.76 |
| 50000 | 0.5 | 61.52 |
| 50000 | 0.2 | 153.81 |
| 50000 | 0.1 | 307.62 |
| 50000 | 0.05 | 615.25 |
| 50000 | 0.02 | 1538.12 |
| 100000 | 1 | 35.96 |
| 100000 | 0.5 | 71.92 |
| 100000 | 0.2 | 179.79 |
| 100000 | 0.1 | 359.59 |
| 100000 | 0.05 | 719.18 |
| 100000 | 0.02 | 1797.94 |

## Artifacts

- `/data/Multitenanthakes/controller/kmeans/train/result/reuse_main_N10000_recall_vs_efs.png`
- `/data/Multitenanthakes/controller/kmeans/train/result/reuse_main_N50000_recall_vs_efs.png`
- `/data/Multitenanthakes/controller/kmeans/train/result/reuse_main_N100000_recall_vs_efs.png`
- `/data/Multitenanthakes/controller/kmeans/train/result/reuse_main_hill_by_n.png`
- `/data/Multitenanthakes/controller/kmeans/train/result/reuse_main_lambda_of_n.png`

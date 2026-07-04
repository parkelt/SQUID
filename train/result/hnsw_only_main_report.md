# ef_search Recall Fit

Model:

`Recall = x^h / (lambda(N)^h + x^h)`, where `x = ef_search * rho / k` and `lambda(N)=lambda0+lambda1*log1p(N)`.

## Final Parameters

- h: 2.2208725
- lambda0: 0.076267888
- lambda1: 0.031809306
- target_recall: 0.9900
- global R2: 0.9834432219353487
- global RMSE: 0.047331

## Per-N Fit Quality

| N | h_free | lambda_free | R2_free | RMSE_free | lambda_fixed | R2_fixed | RMSE_fixed |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10000 | 2.07818 | 0.368393 | 0.981530 | 0.050492 | 0.372488 | 0.981074 | 0.051112 |
| 50000 | 2.22087 | 0.409666 | 0.981955 | 0.049169 | 0.409667 | 0.981955 | 0.049169 |
| 100000 | 2.23705 | 0.450547 | 0.987327 | 0.041252 | 0.450015 | 0.987322 | 0.041260 |

## Required ef_search Examples

| N | rho | required ef_search |
|---:|---:|---:|
| 10000 | 1 | 29.23 |
| 10000 | 0.5 | 58.47 |
| 10000 | 0.2 | 146.17 |
| 10000 | 0.1 | 292.35 |
| 10000 | 0.05 | 584.69 |
| 10000 | 0.02 | 1461.73 |
| 50000 | 1 | 33.29 |
| 50000 | 0.5 | 66.58 |
| 50000 | 0.2 | 166.44 |
| 50000 | 0.1 | 332.88 |
| 50000 | 0.05 | 665.75 |
| 50000 | 0.02 | 1664.38 |
| 100000 | 1 | 35.03 |
| 100000 | 0.5 | 70.07 |
| 100000 | 0.2 | 175.17 |
| 100000 | 0.1 | 350.33 |
| 100000 | 0.05 | 700.67 |
| 100000 | 0.02 | 1751.67 |

## Artifacts

- `/data/Multitenanthakes/controller/kmeans/train/result/hnsw_only_main_N10000_recall_vs_efs.png`
- `/data/Multitenanthakes/controller/kmeans/train/result/hnsw_only_main_N50000_recall_vs_efs.png`
- `/data/Multitenanthakes/controller/kmeans/train/result/hnsw_only_main_N100000_recall_vs_efs.png`
- `/data/Multitenanthakes/controller/kmeans/train/result/hnsw_only_main_hill_by_n.png`
- `/data/Multitenanthakes/controller/kmeans/train/result/hnsw_only_main_lambda_of_n.png`

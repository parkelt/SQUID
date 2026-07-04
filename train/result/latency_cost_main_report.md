# KMeans Latency Cost Fit

Final Cost Model:

`Cost(N,rho)=min(s1*N+s2, a*log2(1+N)+b*min(N,ef*/rho)*log2(1+N)+c)`

The HNSW part is trained only from samples whose PostgreSQL plan is classified as `hnsw`. The scan part is trained only from samples whose measured plan is classified as `seq_scan`.

## Parameters

- a: 0.04935550974
- b: 2.329978811e-05
- c: 0.6854432947
- c1_entry: -0.5067100362
- c2_search: 1.192153331
- s1: 0.0007045106917
- s2: 0.4183713965

## Fit Quality

- entry: R2=0.8747765540612126, RMSE=0.025983439875455382, MAE=0.02387543354245093, samples=3
- search_residual: R2=0.7798920455101251, RMSE=0.9509258983587495, MAE=0.8018750638112102, samples=13
- hnsw_total_on_search_samples: R2=0.7866427642735101, RMSE=0.9509258983587495, MAE=0.8018750638112102, samples=13
- scan: R2=0.9393476114044356, RMSE=0.31163652554472854, MAE=0.28885005279831044, samples=5

## Samples

| stage | N | rho | ef | avg_ms | fit/total | plans | used |
|---|---:|---:|---:|---:|---:|---|---:|
| entry | 10000 | 1 | 1 | 0.159900 | 20/20 | `{"hnsw": 20}` | 1 |
| entry | 50000 | 1 | 1 | 0.227900 | 20/20 | `{"hnsw": 20}` | 1 |
| entry | 100000 | 1 | 1 | 0.338100 | 20/20 | `{"hnsw": 20}` | 1 |
| search | 10000 | 1 | 30 | 0.398250 | 20/20 | `{"hnsw": 20}` | 1 |
| search | 10000 | 0.5 | 59 | 0.575000 | 20/20 | `{"hnsw": 20}` | 1 |
| search | 10000 | 0.2 | 147 | 1.223650 | 20/20 | `{"hnsw": 20}` | 1 |
| search | 10000 | 0.1 | 293 | nan | 0/20 | `{"filter_first_sort": 20}` | 0 |
| search | 10000 | 0.05 | 585 | nan | 0/20 | `{"filter_first_sort": 20}` | 0 |
| search | 10000 | 0.02 | 1462 | nan | 0/20 | `{"filter_first_sort": 20}` | 0 |
| search | 50000 | 1 | 34 | 0.887600 | 20/20 | `{"hnsw": 20}` | 1 |
| search | 50000 | 0.5 | 67 | 1.327150 | 20/20 | `{"hnsw": 20}` | 1 |
| search | 50000 | 0.2 | 167 | 2.571650 | 20/20 | `{"hnsw": 20}` | 1 |
| search | 50000 | 0.1 | 333 | 3.636250 | 20/20 | `{"hnsw": 20}` | 1 |
| search | 50000 | 0.05 | 666 | 4.308450 | 20/20 | `{"hnsw": 20}` | 1 |
| search | 50000 | 0.02 | 1665 | nan | 0/20 | `{"filter_first_sort": 20}` | 0 |
| search | 100000 | 1 | 36 | 1.315150 | 20/20 | `{"hnsw": 20}` | 1 |
| search | 100000 | 0.5 | 71 | 1.402300 | 20/20 | `{"hnsw": 20}` | 1 |
| search | 100000 | 0.2 | 176 | 2.714050 | 20/20 | `{"hnsw": 20}` | 1 |
| search | 100000 | 0.1 | 351 | 4.296000 | 20/20 | `{"hnsw": 20}` | 1 |
| search | 100000 | 0.05 | 701 | 8.061150 | 20/20 | `{"hnsw": 20}` | 1 |
| search | 100000 | 0.02 | 1752 | nan | 0/20 | `{"filter_first_sort": 20}` | 0 |
| scan | 200 | 1 | 1 | 0.206300 | 20/20 | `{"seq_scan": 20}` | 1 |
| scan | 500 | 1 | 1 | 0.613000 | 20/20 | `{"seq_scan": 20}` | 1 |
| scan | 1000 | 1 | 1 | 1.360100 | 20/20 | `{"seq_scan": 20}` | 1 |
| scan | 2000 | 1 | 1 | 2.312300 | 20/20 | `{"seq_scan": 20}` | 1 |
| scan | 5000 | 1 | 1 | 3.729400 | 20/20 | `{"seq_scan": 20}` | 1 |

# KMeans Latency Cost Fit

Final Cost Model:

`Cost(N,rho)=min(s1*N+s2, a*log2(1+N)+b*min(N,ef*/rho)*log2(1+N)+c)`

The HNSW part is trained only from samples whose PostgreSQL plan is classified as `hnsw`. The scan part is trained only from samples whose measured plan is classified as `seq_scan`.

## Parameters

- a: 0.09260006256
- b: 0.0001182384566
- c: 0.03839527507
- c1_entry: -0.7879563563
- c2_search: 0.8263516314
- s1: 0.0003741129032
- s2: 0.0295

## Fit Quality

- entry: R2=1.0, RMSE=7.850462293418876e-17, MAE=5.551115123125783e-17, samples=2
- search_residual: R2=0.989915887630195, RMSE=0.2898086317979934, MAE=0.2369305463099093, samples=3
- hnsw_total_on_search_samples: R2=0.990326149420409, RMSE=0.2898086317979934, MAE=0.2369305463099093, samples=3
- scan: R2=0.9998572715742355, RMSE=0.009385415361366608, MAE=0.008258064516128821, samples=3

## Samples

| stage | N | rho | ef | avg_ms | fit/total | plans | used |
|---|---:|---:|---:|---:|---:|---|---:|
| entry | 10000 | 1 | 1 | 0.442500 | 2/2 | `{"hnsw": 2}` | 1 |
| entry | 50000 | 1 | 1 | 0.657500 | 2/2 | `{"hnsw": 2}` | 1 |
| search | 10000 | 1 | 30 | 0.961500 | 2/2 | `{"hnsw": 2}` | 1 |
| search | 10000 | 0.1 | 293 | nan | 0/2 | `{"filter_first_sort": 2}` | 0 |
| search | 50000 | 1 | 34 | 1.902000 | 2/2 | `{"hnsw": 2}` | 1 |
| search | 50000 | 0.1 | 333 | 7.629000 | 2/2 | `{"hnsw": 2}` | 1 |
| scan | 200 | 1 | 1 | 0.094000 | 2/2 | `{"seq_scan": 2}` | 1 |
| scan | 1000 | 1 | 1 | 0.416000 | 2/2 | `{"seq_scan": 2}` | 1 |
| scan | 5000 | 1 | 1 | 1.898000 | 2/2 | `{"seq_scan": 2}` | 1 |

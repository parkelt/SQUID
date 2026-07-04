# KMeans Latency Cost Fit

Final Cost Model:

`Cost(N,rho)=min(s1*N+s2, a*log2(1+N)+b*min(N,ef*/rho)*log2(1+N)+c)`

The HNSW part is trained only from samples whose PostgreSQL plan is classified as `hnsw`. The scan part is trained only from samples whose measured plan is classified as `seq_scan`.

## Parameters

- a: 0.03284938993
- b: 9.156481334e-06
- c: 2.363972015
- c1_entry: -0.1053110431
- c2_search: 2.469283058
- s1: 0.0006917931626
- s2: 0.126179897

## Candidate Parameters

- joint_same_form: a=0.1870858739, b=8.99624695e-06, c=0.05226775777
- joint_with_inverse_selectivity: a=0.499330058, b=4.482641999e-06, d_inverse_selectivity=0.1135885777, c=-5.563725778

## Fit Quality

- entry: R2=0.6395807747819158, RMSE=0.03431233933805252, MAE=0.031528619054229025, samples=3
- search_residual: R2=0.8688826105465955, RMSE=1.277162217496738, MAE=1.0460531979815153, samples=18
- hnsw_total_on_search_samples: R2=0.8699372144003744, RMSE=1.277162217496738, MAE=1.0460531979815153, samples=18
- joint_same_form_on_search_samples: R2=0.8733458305648912, RMSE=1.2603155139788191, MAE=1.0169467175490423, samples=18
- joint_with_inverse_selectivity_on_search_samples: R2=0.9772023206028919, RMSE=0.534705754004157, MAE=0.4546532291088994, samples=18
- scan: R2=0.9869343328341589, RMSE=0.13856320202106118, MAE=0.12112428722280857, samples=5

## Samples

| stage | N | rho | ef | avg_ms | fit/total | plans | used |
|---|---:|---:|---:|---:|---:|---|---:|
| entry | 10000 | 1 | 1 | 0.316950 | 20/20 | `{"hnsw": 20}` | 1 |
| entry | 50000 | 1 | 1 | 0.454750 | 20/20 | `{"hnsw": 20}` | 1 |
| entry | 100000 | 1 | 1 | 0.407250 | 20/20 | `{"hnsw": 20}` | 1 |
| search | 10000 | 1 | 30 | 0.731850 | 20/20 | `{"hnsw": 20}` | 1 |
| search | 10000 | 0.5 | 59 | 1.122200 | 20/20 | `{"hnsw": 20}` | 1 |
| search | 10000 | 0.2 | 147 | 2.245700 | 20/20 | `{"hnsw": 20}` | 1 |
| search | 10000 | 0.1 | 293 | 3.188850 | 20/20 | `{"hnsw": 20}` | 1 |
| search | 10000 | 0.05 | 585 | 3.640300 | 20/20 | `{"hnsw": 20}` | 1 |
| search | 10000 | 0.02 | 1462 | 6.697300 | 20/20 | `{"hnsw": 20}` | 1 |
| search | 50000 | 1 | 34 | 2.006450 | 20/20 | `{"hnsw": 20}` | 1 |
| search | 50000 | 0.5 | 67 | 2.304700 | 20/20 | `{"hnsw": 20}` | 1 |
| search | 50000 | 0.2 | 167 | 3.325300 | 20/20 | `{"hnsw": 20}` | 1 |
| search | 50000 | 0.1 | 333 | 3.794700 | 20/20 | `{"hnsw": 20}` | 1 |
| search | 50000 | 0.05 | 666 | 5.860650 | 20/20 | `{"hnsw": 20}` | 1 |
| search | 50000 | 0.02 | 1665 | 11.538650 | 20/20 | `{"hnsw": 20}` | 1 |
| search | 100000 | 1 | 36 | 2.118500 | 20/20 | `{"hnsw": 20}` | 1 |
| search | 100000 | 0.5 | 71 | 2.145900 | 20/20 | `{"hnsw": 20}` | 1 |
| search | 100000 | 0.2 | 176 | 3.189100 | 20/20 | `{"hnsw": 20}` | 1 |
| search | 100000 | 0.1 | 351 | 4.438500 | 20/20 | `{"hnsw": 20}` | 1 |
| search | 100000 | 0.05 | 701 | 7.236800 | 20/20 | `{"hnsw": 20}` | 1 |
| search | 100000 | 0.02 | 1752 | 14.652000 | 20/20 | `{"hnsw": 20}` | 1 |
| scan | 200 | 1 | 1 | 0.151400 | 20/20 | `{"seq_scan": 20}` | 1 |
| scan | 500 | 1 | 1 | 0.379100 | 20/20 | `{"seq_scan": 20}` | 1 |
| scan | 1000 | 1 | 1 | 0.871000 | 20/20 | `{"seq_scan": 20}` | 1 |
| scan | 2000 | 1 | 1 | 1.759550 | 20/20 | `{"seq_scan": 20}` | 1 |
| scan | 5000 | 1 | 1 | 3.488450 | 20/20 | `{"seq_scan": 20}` | 1 |

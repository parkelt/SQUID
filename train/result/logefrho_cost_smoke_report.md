# logN(a+b*ef/rho)+c Cost Model Fit

Model:

`T_ms = a*ln(N) + b*(route_ef*ln(N)) + c`, where `route_ef=ceil(base_ef/rho)`.

## Parameters

- a: 0.7735344582
- b: 0.001416227906
- c: -6.426557545

## Fit Quality

- train: R2=0.8561441240580091, RMSE=0.6676138739153737, MAE=0.49143514797223276, Pearson=0.925280565049331, samples=7
- test: R2=None, RMSE=2.5029424552429678, MAE=2.5029424552429678, Pearson=None, samples=1
- all: R2=0.8926692838547375, RMSE=1.083090423670142, MAE=0.7428735613810747, Pearson=0.970493671097899, samples=8

## Samples

| split | N | rho | base_ef | route_ef | median_ms | fit/total | plans |
|---|---:|---:|---:|---:|---:|---:|---|
| train | 10000 | 1 | 10 | 10 | 1.095000 | 1/1 | `{"hnsw": 1}` |
| train | 10000 | 1 | 40 | 40 | 1.339000 | 1/1 | `{"hnsw": 1}` |
| train | 10000 | 0.1 | 10 | 100 | 1.936000 | 1/1 | `{"hnsw": 1}` |
| train | 10000 | 0.1 | 40 | 400 | 5.596000 | 1/1 | `{"hnsw": 1}` |
| train | 100000 | 1 | 10 | 10 | 1.308000 | 1/1 | `{"hnsw": 1}` |
| train | 100000 | 1 | 40 | 40 | 3.439000 | 1/1 | `{"hnsw": 1}` |
| train | 100000 | 0.1 | 10 | 100 | 5.136000 | 1/1 | `{"hnsw": 1}` |
| test | 100000 | 0.1 | 40 | 400 | 11.504000 | 1/1 | `{"hnsw": 1}` |

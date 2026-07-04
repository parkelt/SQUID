# PostgreSQL Cost Model Evaluation

This report compares PostgreSQL estimated cost with measured warm-cache latency on the same sample tables used by KMeans/SQUID latency training.

## Summary

- samples: 4
- default_hnsw_rate: 1.0
- hnsw_actual_best_rate: 0.5
- default_actual_best_rate: 0.5
- pg_cost_best_actual_best_rate: 1.0

## Cost-Latency Quality

- default_plan_cost_vs_default_latency: R2=0.35717939133263965, Pearson=0.597644870581719, Spearman=0.7999999999999999, RMSE=0.46521253544889424, MAE=0.33155343167415924, samples=4
- hnsw_cost_vs_hnsw_latency: R2=0.9980937772937394, Pearson=0.999046434002814, Spearman=1.0, RMSE=0.8071849842207262, MAE=0.6960393133004052, samples=4
- seq_cost_vs_seq_latency: R2=0.7904441595452654, Pearson=0.8890692658872342, Spearman=1.0, RMSE=8.236151099746325, MAE=6.828378475968593, samples=4
- filter_cost_vs_filter_latency: R2=0.9519244331865138, Pearson=0.9756661484270702, Spearman=0.7999999999999999, RMSE=5.445373471821373, MAE=4.581256293845542, samples=4
- all_candidate_cost_vs_candidate_latency: R2=0.8931004928332035, Pearson=0.9450399424538645, Spearman=0.9300699300699302, RMSE=6.777287380773422, MAE=5.219703899655708, samples=12

## Samples

| N | rho | ef | default | default_ms | default_cost | hnsw_ms | hnsw_cost | seq_ms | seq_cost | filter_ms | filter_cost | cost_best | actual_best |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 10000 | 1 | 30 | hnsw | 0.853000 | 192.510000 | 0.603500 | 192.510000 | 7.188500 | 1081.120000 | 8.171500 | 1278.910000 | hnsw | hnsw |
| 10000 | 0.01 | 2924 | hnsw | 0.233000 | 265.350000 | 15.061500 | 4479.480000 | 1.623000 | 842.240000 | 0.203000 | 265.350000 | filter | filter |
| 100000 | 1 | 36 | hnsw | 1.550500 | 270.790000 | 1.104500 | 270.790000 | 48.180000 | 9694.600000 | 60.238000 | 11561.890000 | hnsw | hnsw |
| 100000 | 0.01 | 3504 | hnsw | 1.677000 | 2685.880000 | 46.128000 | 12203.120000 | 20.578000 | 8441.030000 | 1.550500 | 2685.880000 | filter | filter |

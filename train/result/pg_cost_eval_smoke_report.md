# PostgreSQL Cost Model Evaluation

This report compares PostgreSQL estimated cost with measured warm-cache latency on the same sample tables used by KMeans/SQUID latency training.

## Summary

- samples: 4
- default_hnsw_rate: 1.0
- hnsw_actual_best_rate: 0.5
- default_actual_best_rate: 0.5
- pg_cost_best_actual_best_rate: 1.0

## Cost-Latency Quality

- default_plan_cost_vs_default_latency: R2=0.006246566588004154, Pearson=0.07903522371704974, Spearman=0.0, RMSE=0.8500351382638199, MAE=0.6384782125095911, samples=4
- hnsw_cost_vs_hnsw_latency: R2=0.9979974375500275, Pearson=0.9989982169904148, Spearman=1.0, RMSE=0.8097910300186529, MAE=0.6865759976747445, samples=4
- seq_cost_vs_seq_latency: R2=0.7522174697943759, Pearson=0.8673047156532565, Spearman=1.0, RMSE=8.35604631939685, MAE=6.823156179680586, samples=4
- filter_cost_vs_filter_latency: R2=0.9460269215320437, Pearson=0.9726391527858848, Spearman=0.7999999999999999, RMSE=5.686383831247317, MAE=4.793195194402278, samples=4
- all_candidate_cost_vs_candidate_latency: R2=0.8788177908750746, Pearson=0.9374528206128961, Spearman=0.9300699300699302, RMSE=6.998115209512314, MAE=5.1810474310651, samples=12

## Samples

| N | rho | ef | default | default_ms | default_cost | hnsw_ms | hnsw_cost | seq_ms | seq_cost | filter_ms | filter_cost | cost_best | actual_best |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 10000 | 1 | 30 | hnsw | 1.660000 | 192.510000 | 0.711500 | 192.510000 | 7.441000 | 1081.120000 | 8.243000 | 1278.910000 | hnsw | hnsw |
| 10000 | 0.01 | 2924 | hnsw | 0.223000 | 265.350000 | 15.035000 | 4479.480000 | 2.411000 | 842.240000 | 0.209000 | 265.350000 | filter | filter |
| 100000 | 1 | 36 | hnsw | 2.610500 | 270.790000 | 1.466000 | 270.790000 | 45.812000 | 9694.600000 | 59.461500 | 11561.890000 | hnsw | hnsw |
| 100000 | 0.01 | 3504 | hnsw | 1.656500 | 2829.550000 | 45.401000 | 12161.510000 | 18.227500 | 8442.670000 | 1.657500 | 2829.550000 | filter | filter |

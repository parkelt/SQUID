# PostgreSQL Cost Model Evaluation

This report compares PostgreSQL estimated cost with measured warm-cache latency on the same sample tables used by KMeans/SQUID latency training.

## Summary

- samples: 4
- default_hnsw_rate: 0.5
- hnsw_actual_best_rate: 0.5
- default_actual_best_rate: 1.0
- pg_cost_best_actual_best_rate: 1.0

## Cost-Latency Quality

- default_plan_cost_vs_default_latency: R2=0.05985181516169691, Pearson=0.244646306249853, Spearman=0.0, RMSE=0.5594534693083382, MAE=0.4563872194753458, samples=4
- hnsw_cost_vs_hnsw_latency: R2=0.9980827612500507, Pearson=0.9990409207084815, Spearman=1.0, RMSE=0.7471293086567753, MAE=0.6442428224868028, samples=4
- seq_cost_vs_seq_latency: R2=0.7421266741314917, Pearson=0.8614677441039168, Spearman=1.0, RMSE=9.060591592882558, MAE=7.442376333065765, samples=4
- filter_cost_vs_filter_latency: R2=0.944666730015292, Pearson=0.9719396740617656, Spearman=0.7999999999999999, RMSE=5.752078102623245, MAE=4.842228876792876, samples=4
- all_candidate_cost_vs_candidate_latency: R2=0.8653632515190213, Pearson=0.9302490266154658, Spearman=0.9300699300699302, RMSE=7.386541669087608, MAE=5.680250573354485, samples=12

## Samples

| N | rho | ef | default | default_ms | default_cost | hnsw_ms | hnsw_cost | seq_ms | seq_cost | filter_ms | filter_cost | cost_best | actual_best |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 10000 | 1 | 30 | hnsw | 1.502000 | 192.510000 | 0.692500 | 192.510000 | 7.211000 | 1081.120000 | 8.324000 | 1278.910000 | hnsw | hnsw |
| 10000 | 0.01 | 2924 | filter_first_sort | 0.221000 | 265.350000 | 14.073000 | 4479.480000 | 1.565500 | 842.240000 | 0.200000 | 265.350000 | filter_first_sort | filter_first_sort |
| 100000 | 1 | 36 | hnsw | 1.660000 | 270.790000 | 1.156000 | 270.790000 | 47.810500 | 9694.600000 | 59.304500 | 11561.890000 | hnsw | hnsw |
| 100000 | 0.01 | 3504 | filter_first_sort | 1.466500 | 2798.150000 | 42.710000 | 12170.210000 | 18.066500 | 8442.300000 | 1.349000 | 2798.150000 | filter_first_sort | filter_first_sort |

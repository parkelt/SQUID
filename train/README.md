# KMeans ef_search Recall Fitting

This directory contains the training code for the adaptive `ef_search` model used by the KMeans/SQUID Cost Model.

The fitted recall model is:

```text
Recall = x^h / (lambda(N)^h + x^h)
x = ef_search * rho / k
lambda(N) = lambda0 + lambda1 * log1p(N)
```

Training is two-stage:

1. For each fixed table size `N`, fit a Hill curve and obtain a local `h_N` and `lambda_N`.
2. Use the median `h_N` as the global `h`, refit each `lambda_N`, and fit `lambda(N)` as a linear function of `log1p(N)`.

Run a default training pass:

```bash
cd /data/Multitenanthakes
python3 controller/kmeans/train/fit_efs_recall.py   --target-recall 0.99   --topk 10
```

Useful faster smoke test:

```bash
cd /data/Multitenanthakes
python3 controller/kmeans/train/fit_efs_recall.py   --n-values 5000,10000   --rho-values 1.0,0.2,0.05   --efs-values 10,40,160   --query-limit 3   --target-recall 0.99   --tag smoke
```

Outputs are written to `controller/kmeans/train/result/`:

- `*_raw.csv`: measured `(N, rho, ef_search, Recall@k)` samples.
- `*_per_n_fit.csv`: per-`N` Hill fit quality.
- `*_model.json`: final `h`, `lambda0`, `lambda1`, and fit diagnostics.
- `*_report.md`: human-readable summary.
- `*.png`: diagnostic plots when matplotlib is available.

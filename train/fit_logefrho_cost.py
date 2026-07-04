from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import re
import sys
from typing import Iterable, Sequence

import numpy as np
from psycopg2 import sql

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from controller.kmeans.train.fit_efs_recall import (  # noqa: E402
    _configure_index_build,
    _hnsw_index_exists,
    _safe_index_name,
    _safe_suffix,
    _table_count,
    _table_exists,
    parse_float_list,
    parse_int_list,
)
from services.config import get_db_connection  # noqa: E402

RESULT_DIR = Path(__file__).resolve().parent / "result"
_HNSW_EF_SEARCH_MAX = 5000


@dataclass(frozen=True)
class LogEfRhoSample:
    table_name: str
    table_vectors: int
    rho: float
    filter_threshold: int
    topk: int
    base_ef: int
    route_ef: int
    query_count: int
    fit_query_count: int
    avg_ms: float
    std_ms: float
    plan_kind_counts: str
    use_in_fit: bool
    split: str
    log_n: float
    search_work: float


def _write_csv(path: Path, rows: Sequence[object], fallback_fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(asdict(rows[0]).keys()) if rows else list(fallback_fields)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)


def _safe_filter_index_name(table_name: str) -> str:
    return f"{re.sub(r'[^a-zA-Z0-9_]+', '_', table_name).strip('_').lower()[:45]}_filter_idx"


def _ensure_sample_table(
    cur,
    *,
    source_table: str,
    table_name: str,
    table_vectors: int,
    rebuild: bool,
    hnsw_m: int,
    hnsw_ef_construction: int,
    ensure_filter_index: bool,
) -> None:
    if rebuild and _table_exists(cur, table_name):
        cur.execute(sql.SQL("DROP TABLE {};").format(sql.Identifier(table_name)))

    if not _table_exists(cur, table_name):
        print(f"[logefrho-fit] create sample table {table_name}, N={table_vectors}")
        cur.execute(
            sql.SQL(
                """
                CREATE UNLOGGED TABLE {} AS
                SELECT
                    block_id,
                    document_id,
                    vector,
                    ((hashtext(block_id::text)::bigint + 2147483648) % 1000000)::integer AS filter_bucket
                FROM {}
                WHERE vector IS NOT NULL
                ORDER BY md5(block_id::text)
                LIMIT {};
                """
            ).format(sql.Identifier(table_name), sql.Identifier(source_table), sql.Literal(int(table_vectors)))
        )

    actual = _table_count(cur, table_name)
    if actual < int(table_vectors):
        raise RuntimeError(f"{table_name} has only {actual} rows, expected {table_vectors}")

    if not _hnsw_index_exists(cur, table_name):
        index_name = _safe_index_name(table_name)
        print(f"[logefrho-fit] build HNSW index {index_name} on {table_name}")
        _configure_index_build(cur)
        cur.execute(
            sql.SQL(
                """
                CREATE INDEX {} ON {} USING hnsw (vector vector_l2_ops)
                WITH (m = {}, ef_construction = {});
                """
            ).format(
                sql.Identifier(index_name),
                sql.Identifier(table_name),
                sql.Literal(int(hnsw_m)),
                sql.Literal(int(hnsw_ef_construction)),
            )
        )

    if ensure_filter_index:
        index_name = _safe_filter_index_name(table_name)
        cur.execute(
            """
            SELECT 1
            FROM pg_indexes
            WHERE schemaname = current_schema()
              AND tablename = %s
              AND indexname = %s
            LIMIT 1;
            """,
            [str(table_name), str(index_name)],
        )
        if cur.fetchone() is None:
            print(f"[logefrho-fit] build filter index {index_name} on {table_name}")
            cur.execute(sql.SQL("CREATE INDEX {} ON {} (filter_bucket);").format(sql.Identifier(index_name), sql.Identifier(table_name)))
    cur.execute(sql.SQL("ANALYZE {};").format(sql.Identifier(table_name)))


def _load_query_vectors(cur, table_name: str, query_limit: int, query_offset: int) -> list[str]:
    cur.execute(
        sql.SQL(
            """
            SELECT vector::text
            FROM {}
            WHERE vector IS NOT NULL
            ORDER BY md5((block_id + 7919)::text)
            OFFSET %s
            LIMIT %s;
            """
        ).format(sql.Identifier(table_name)),
        [int(query_offset), int(query_limit)],
    )
    vectors = [str(row[0]) for row in cur.fetchall()]
    if not vectors:
        raise RuntimeError(f"No query vectors found in {table_name}")
    return vectors


def _reset_plan_settings(cur) -> None:
    cur.execute("SET enable_seqscan = on;")
    cur.execute("SET enable_indexscan = on;")
    cur.execute("SET enable_bitmapscan = on;")
    cur.execute("SET enable_sort = on;")
    cur.execute("SET max_parallel_workers_per_gather = 0;")
    cur.execute("SET jit = off;")


def _force_hnsw_settings(cur) -> None:
    cur.execute("SET enable_seqscan = off;")
    cur.execute("SET enable_indexscan = on;")
    cur.execute("SET enable_bitmapscan = off;")
    cur.execute("SET enable_sort = off;")
    cur.execute("SET max_parallel_workers_per_gather = 0;")
    cur.execute("SET jit = off;")


def _walk_plan_nodes(plan: dict[str, object]) -> Iterable[dict[str, object]]:
    yield plan
    for child in plan.get("Plans", []) or []:
        if isinstance(child, dict):
            yield from _walk_plan_nodes(child)


def _classify_plan(plan: dict[str, object]) -> str:
    nodes = list(_walk_plan_nodes(plan))
    for node in nodes:
        node_type = str(node.get("Node Type", "")).lower()
        index_name = str(node.get("Index Name", "")).lower()
        order_by = " ".join(str(item).lower() for item in node.get("Order By", []) or [])
        if node_type == "index scan" and (index_name.endswith("_hnsw_idx") or "<->" in order_by):
            return "hnsw"
    node_types = [str(node.get("Node Type", "")).lower() for node in nodes]
    if any(kind in {"bitmap index scan", "bitmap heap scan"} for kind in node_types):
        return "filter_first_sort"
    if any(kind == "seq scan" for kind in node_types):
        return "seq_scan"
    if any(kind == "index scan" for kind in node_types):
        return "other_index"
    return "other"


def _run_explain_json(
    cur,
    *,
    table_name: str,
    query_vector: str,
    topk: int,
    filter_threshold: int,
    route_ef: int,
) -> dict[str, object]:
    cur.execute(sql.SQL("SET hnsw.ef_search = {};").format(sql.Literal(max(1, int(route_ef)))))
    cur.execute(
        sql.SQL(
            """
            EXPLAIN (ANALYZE, TIMING OFF, FORMAT JSON)
            SELECT block_id
            FROM {}
            WHERE filter_bucket < %s
            ORDER BY vector <-> %s
            LIMIT %s;
            """
        ).format(sql.Identifier(table_name)),
        [int(filter_threshold), str(query_vector), int(topk)],
    )
    payload = cur.fetchone()[0]
    return payload[0]


def _measure_sample(
    cur,
    *,
    table_name: str,
    table_vectors: int,
    rho: float,
    base_ef: int,
    topk: int,
    queries: Sequence[str],
    repeats: int,
    max_ef_search: int,
    split: str,
) -> LogEfRhoSample:
    threshold = max(1, min(1000000, int(round(float(rho) * 1000000.0))))
    route_ef = max(1, int(math.ceil(float(base_ef) / max(1e-12, float(rho)))))
    route_ef = min(int(route_ef), int(max_ef_search), int(_HNSW_EF_SEARCH_MAX), int(table_vectors))
    timings: list[float] = []
    plan_counts: dict[str, int] = {}
    for qvec in queries:
        for _ in range(max(1, int(repeats))):
            _force_hnsw_settings(cur)
            result = _run_explain_json(
                cur,
                table_name=table_name,
                query_vector=qvec,
                topk=int(topk),
                filter_threshold=int(threshold),
                route_ef=int(route_ef),
            )
            plan_kind = _classify_plan(result["Plan"])
            plan_counts[plan_kind] = int(plan_counts.get(plan_kind, 0)) + 1
            if plan_kind == "hnsw":
                timings.append(float(result.get("Execution Time", float("nan"))))
    log_n = math.log(float(max(2, int(table_vectors))))
    search_work = float(route_ef) * float(log_n)
    return LogEfRhoSample(
        table_name=str(table_name),
        table_vectors=int(table_vectors),
        rho=float(rho),
        filter_threshold=int(threshold),
        topk=int(topk),
        base_ef=int(base_ef),
        route_ef=int(route_ef),
        query_count=int(len(queries) * max(1, int(repeats))),
        fit_query_count=int(len(timings)),
        avg_ms=float(np.median(np.asarray(timings, dtype=np.float64))) if timings else float("nan"),
        std_ms=float(np.std(np.asarray(timings, dtype=np.float64))) if timings else float("nan"),
        plan_kind_counts=json.dumps(dict(sorted(plan_counts.items())), sort_keys=True),
        use_in_fit=bool(timings),
        split=str(split),
        log_n=float(log_n),
        search_work=float(search_work),
    )


def _quality(actual: Sequence[float], pred: Sequence[float]) -> dict[str, float | None]:
    ya = np.asarray(actual, dtype=np.float64)
    yp = np.asarray(pred, dtype=np.float64)
    mask = np.isfinite(ya) & np.isfinite(yp)
    ya = ya[mask]
    yp = yp[mask]
    if len(ya) == 0:
        return {"r2": None, "rmse_ms": None, "mae_ms": None, "pearson": None, "sample_count": 0}
    residual = ya - yp
    ss_res = float(np.sum(residual * residual))
    ss_tot = float(np.sum((ya - float(np.mean(ya))) ** 2))
    pearson = float(np.corrcoef(ya, yp)[0, 1]) if len(ya) >= 2 and float(np.std(ya)) > 0.0 and float(np.std(yp)) > 0.0 else None
    return {
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0.0 else None,
        "rmse_ms": float(math.sqrt(np.mean(residual * residual))),
        "mae_ms": float(np.mean(np.abs(residual))),
        "pearson": pearson,
        "sample_count": int(len(ya)),
    }


def _fit_nnls(rows: Sequence[LogEfRhoSample]) -> tuple[np.ndarray, dict[str, float | None]]:
    if len(rows) < 3:
        raise RuntimeError("Need at least three samples to fit a,b,c")
    design = np.column_stack([
        np.asarray([row.log_n for row in rows], dtype=np.float64),
        np.asarray([row.search_work for row in rows], dtype=np.float64),
        np.ones(len(rows), dtype=np.float64),
    ])
    y = np.asarray([row.avg_ms for row in rows], dtype=np.float64)

    best_coef = np.zeros(design.shape[1], dtype=np.float64)
    best_sse = float(np.sum(y * y))
    feature_count = int(design.shape[1])
    for mask in range(1, 1 << feature_count):
        active = [idx for idx in range(feature_count) if mask & (1 << idx)]
        sub_design = design[:, active]
        sub_coef, *_ = np.linalg.lstsq(sub_design, y, rcond=None)
        if np.any(sub_coef < -1e-10):
            continue
        coef = np.zeros(feature_count, dtype=np.float64)
        coef[active] = np.maximum(sub_coef, 0.0)
        residual = y - design @ coef
        sse = float(np.sum(residual * residual))
        if sse < best_sse:
            best_sse = sse
            best_coef = coef

    pred = design @ best_coef
    return np.asarray(best_coef, dtype=np.float64), _quality(y, pred)

def _predict(rows: Sequence[LogEfRhoSample], coef: Sequence[float]) -> list[float]:
    a, b, c = [float(v) for v in coef]
    return [a * float(row.log_n) + b * float(row.search_work) + c for row in rows]


def fit_logefrho_cost(args: argparse.Namespace) -> dict[str, object]:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(int(args.seed))
    n_values = parse_int_list(args.n_values)
    rho_values = parse_float_list(args.rho_values)
    base_ef_values = parse_int_list(args.base_ef_values)
    rows: list[LogEfRhoSample] = []

    conn = get_db_connection()
    conn.autocommit = True
    cur = conn.cursor()
    try:
        tables: dict[int, str] = {}
        for n_value in n_values:
            table_name = f"{args.table_prefix}_{_safe_suffix(int(n_value))}"
            _ensure_sample_table(
                cur,
                source_table=str(args.source_table),
                table_name=table_name,
                table_vectors=int(n_value),
                rebuild=bool(args.rebuild),
                hnsw_m=int(args.hnsw_m),
                hnsw_ef_construction=int(args.hnsw_ef_construction),
                ensure_filter_index=bool(args.ensure_filter_index),
            )
            tables[int(_table_count(cur, table_name))] = table_name

        for n_value, table_name in sorted(tables.items()):
            queries = _load_query_vectors(cur, table_name, int(args.query_limit), int(args.query_offset))
            for rho in rho_values:
                for base_ef in base_ef_values:
                    split = "test" if rng.random() < float(args.test_fraction) else "train"
                    row = _measure_sample(
                        cur,
                        table_name=table_name,
                        table_vectors=int(n_value),
                        rho=float(rho),
                        base_ef=int(base_ef),
                        topk=int(args.topk),
                        queries=queries,
                        repeats=int(args.repeats),
                        max_ef_search=int(args.max_ef_search),
                        split=split,
                    )
                    rows.append(row)
                    print(
                        f"[logefrho-fit] N={n_value}, rho={rho:g}, base_ef={base_ef}, route_ef={row.route_ef}, "
                        f"avg={row.avg_ms:.4f} ms, split={split}, fit={row.fit_query_count}/{row.query_count}, plans={row.plan_kind_counts}",
                        flush=True,
                    )
    finally:
        try:
            _reset_plan_settings(cur)
        except Exception:
            pass
        cur.close()
        conn.close()

    fit_rows = [row for row in rows if row.use_in_fit and math.isfinite(float(row.avg_ms))]
    train_rows = [row for row in fit_rows if row.split == "train"]
    test_rows = [row for row in fit_rows if row.split == "test"]
    if len(train_rows) < 3:
        train_rows = fit_rows
        test_rows = []
    coef, train_quality = _fit_nnls(train_rows)
    a, b, c = [float(value) for value in coef]
    all_quality = _quality([row.avg_ms for row in fit_rows], _predict(fit_rows, coef))
    test_quality = _quality([row.avg_ms for row in test_rows], _predict(test_rows, coef)) if test_rows else {"r2": None, "rmse_ms": None, "mae_ms": None, "pearson": None, "sample_count": 0}

    summary: dict[str, object] = {
        "model": "T_ms = a*ln(N) + b*(route_ef*ln(N)) + c, route_ef=ceil(base_ef/rho)",
        "fit_method": "nonnegative_least_squares",
        "parameters": {"a": a, "b": b, "c": c},
        "fit_quality": {"train": train_quality, "test": test_quality, "all": all_quality},
        "sample_counts": {
            "all_rows": int(len(rows)),
            "fit_rows": int(len(fit_rows)),
            "train_rows": int(len(train_rows)),
            "test_rows": int(len(test_rows)),
        },
        "settings": {
            "source_table": str(args.source_table),
            "table_prefix": str(args.table_prefix),
            "n_values": [int(v) for v in sorted(tables)],
            "rho_values": [float(v) for v in rho_values],
            "base_ef_values": [int(v) for v in base_ef_values],
            "topk": int(args.topk),
            "query_limit": int(args.query_limit),
            "repeats": int(args.repeats),
            "max_ef_search": int(args.max_ef_search),
            "hnsw_m": int(args.hnsw_m),
            "hnsw_ef_construction": int(args.hnsw_ef_construction),
            "ensure_filter_index": bool(args.ensure_filter_index),
            "test_fraction": float(args.test_fraction),
            "seed": int(args.seed),
            "latency_statistic": "median",
        },
    }

    raw_csv = output_dir / f"{args.tag}_raw.csv"
    pred_csv = output_dir / f"{args.tag}_predictions.csv"
    model_json = output_dir / f"{args.tag}_model.json"
    report_md = output_dir / f"{args.tag}_report.md"
    _write_csv(raw_csv, rows, [field.name for field in LogEfRhoSample.__dataclass_fields__.values()])
    _write_predictions(pred_csv, rows, coef)
    _write_json(model_json, {**summary, "raw_csv": str(raw_csv), "prediction_csv": str(pred_csv), "report": str(report_md)})
    _write_report(report_md, rows, summary, coef)
    print("[logefrho-fit] final model")
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    print(f"[logefrho-fit] raw: {raw_csv}")
    print(f"[logefrho-fit] model: {model_json}")
    print(f"[logefrho-fit] report: {report_md}")
    return summary


def _write_predictions(path: Path, rows: Sequence[LogEfRhoSample], coef: Sequence[float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "split",
        "table_vectors",
        "rho",
        "base_ef",
        "route_ef",
        "log_n",
        "search_work",
        "avg_ms",
        "pred_ms",
        "residual_ms",
        "use_in_fit",
        "plan_kind_counts",
    ]
    preds = _predict(rows, coef)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row, pred in zip(rows, preds):
            actual = float(row.avg_ms) if math.isfinite(float(row.avg_ms)) else float("nan")
            writer.writerow(
                {
                    "split": row.split,
                    "table_vectors": row.table_vectors,
                    "rho": row.rho,
                    "base_ef": row.base_ef,
                    "route_ef": row.route_ef,
                    "log_n": row.log_n,
                    "search_work": row.search_work,
                    "avg_ms": row.avg_ms,
                    "pred_ms": pred,
                    "residual_ms": actual - float(pred) if math.isfinite(actual) else float("nan"),
                    "use_in_fit": int(row.use_in_fit),
                    "plan_kind_counts": row.plan_kind_counts,
                }
            )


def _write_report(path: Path, rows: Sequence[LogEfRhoSample], summary: dict[str, object], coef: Sequence[float]) -> None:
    params = summary["parameters"]
    quality = summary["fit_quality"]
    lines = [
        "# logN(a+b*ef/rho)+c Cost Model NNLS Fit",
        "",
        "Model:",
        "",
        "`T_ms = a*ln(N) + b*(route_ef*ln(N)) + c`, where `route_ef=ceil(base_ef/rho)`.",
        "",
        "## Parameters",
        "",
        f"- a: {float(params['a']):.10g}",
        f"- b: {float(params['b']):.10g}",
        f"- c: {float(params['c']):.10g}",
        "",
        "## Fit Quality",
        "",
    ]
    for name, item in quality.items():
        lines.append(
            f"- {name}: R2={item.get('r2')}, RMSE={item.get('rmse_ms')}, MAE={item.get('mae_ms')}, Pearson={item.get('pearson')}, samples={item.get('sample_count')}"
        )
    lines.extend([
        "",
        "## Samples",
        "",
        "| split | N | rho | base_ef | route_ef | median_ms | fit/total | plans |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ])
    for row in rows:
        lines.append(
            f"| {row.split} | {row.table_vectors} | {row.rho:g} | {row.base_ef} | {row.route_ef} | {row.avg_ms:.6f} | {row.fit_query_count}/{row.query_count} | `{row.plan_kind_counts}` |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fit T=a*ln(N)+b*(route_ef*ln(N))+c with nonnegative least squares.")
    parser.add_argument("--source-table", default="documentblocks")
    parser.add_argument("--table-prefix", default="kmeans_train_latency_hnsw")
    parser.add_argument("--n-values", default="10000,20000,50000,100000,200000,500000,1000000")
    parser.add_argument("--rho-values", default="1.0,0.8,0.5,0.3,0.2,0.1,0.07,0.05,0.03,0.02,0.01")
    parser.add_argument("--base-ef-values", default="5,10,20,30,40,60,80,120,160,240,320,480,640")
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--query-limit", type=int, default=2)
    parser.add_argument("--query-offset", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--max-ef-search", type=int, default=_HNSW_EF_SEARCH_MAX)
    parser.add_argument("--hnsw-m", type=int, default=16)
    parser.add_argument("--hnsw-ef-construction", type=int, default=64)
    parser.add_argument("--ensure-filter-index", action="store_true", default=True)
    parser.add_argument("--no-ensure-filter-index", action="store_false", dest="ensure_filter_index")
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--test-fraction", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output-dir", type=Path, default=RESULT_DIR)
    parser.add_argument("--tag", default="logefrho_cost")
    return parser


def main() -> None:
    fit_logefrho_cost(build_arg_parser().parse_args())


if __name__ == "__main__":
    main()

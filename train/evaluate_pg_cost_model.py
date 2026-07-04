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
    required_base_efs,
    route_efs_from_base,
)
from controller.kmeans.train.fit_latency_cost import _load_query_vectors  # noqa: E402
from services.config import get_db_connection  # noqa: E402

RESULT_DIR = Path(__file__).resolve().parent / "result"


@dataclass(frozen=True)
class PgCostRow:
    table_name: str
    table_vectors: int
    rho: float
    filter_threshold: int
    topk: int
    ef_search: int
    base_ef: float
    default_plan: str
    default_cost: float
    default_ms: float
    default_plan_counts: str
    hnsw_plan: str
    hnsw_cost: float
    hnsw_ms: float
    hnsw_plan_counts: str
    seq_plan: str
    seq_cost: float
    seq_ms: float
    seq_plan_counts: str
    filter_plan: str
    filter_cost: float
    filter_ms: float
    filter_plan_counts: str
    pg_cost_best: str
    actual_best: str
    default_is_actual_best: bool
    pg_cost_best_is_actual_best: bool
    default_uses_hnsw: bool
    hnsw_is_actual_best: bool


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


def _load_efs_model(path: Path) -> dict[str, float]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        "h": float(payload["h"]),
        "lambda0": float(payload["lambda0"]),
        "lambda1": float(payload["lambda1"]),
        "target_recall": float(payload.get("target_recall", 0.99)),
    }


def _ensure_filter_index(cur, table_name: str) -> None:
    index_name = f"{re.sub(r'[^a-zA-Z0-9_]+', '_', table_name).strip('_').lower()[:45]}_filter_idx"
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
        print(f"[pg-cost] build filter index {index_name} on {table_name}")
        cur.execute(sql.SQL("CREATE INDEX {} ON {} (filter_bucket);").format(sql.Identifier(index_name), sql.Identifier(table_name)))
    cur.execute(sql.SQL("ANALYZE {};").format(sql.Identifier(table_name)))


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
        print(f"[pg-cost] create sample table {table_name}, N={table_vectors}")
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
        print(f"[pg-cost] build HNSW index {index_name} on {table_name}")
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
        _ensure_filter_index(cur, table_name)
    else:
        cur.execute(sql.SQL("ANALYZE {};").format(sql.Identifier(table_name)))


def _reset_plan_settings(cur) -> None:
    for command in (
        "SET enable_seqscan = on;",
        "SET enable_indexscan = on;",
        "SET enable_bitmapscan = on;",
        "SET enable_sort = on;",
    ):
        cur.execute(command)


def _apply_mode_settings(cur, mode: str) -> None:
    _reset_plan_settings(cur)
    if mode == "default":
        return
    if mode == "hnsw":
        cur.execute("SET enable_seqscan = off;")
        cur.execute("SET enable_bitmapscan = off;")
        cur.execute("SET enable_indexscan = on;")
        cur.execute("SET enable_sort = off;")
        return
    if mode == "seq":
        cur.execute("SET enable_seqscan = on;")
        cur.execute("SET enable_indexscan = off;")
        cur.execute("SET enable_bitmapscan = off;")
        cur.execute("SET enable_sort = on;")
        return
    if mode == "filter":
        cur.execute("SET enable_seqscan = off;")
        cur.execute("SET enable_indexscan = off;")
        cur.execute("SET enable_bitmapscan = on;")
        cur.execute("SET enable_sort = on;")
        return
    raise ValueError(f"unknown mode: {mode}")


def _walk_plan_nodes(plan: dict[str, object]) -> Iterable[dict[str, object]]:
    yield plan
    for child in plan.get("Plans", []) or []:
        if isinstance(child, dict):
            yield from _walk_plan_nodes(child)


def _classify_json_plan(plan: dict[str, object]) -> str:
    nodes = list(_walk_plan_nodes(plan))
    node_types = [str(node.get("Node Type", "")).lower() for node in nodes]
    index_names = [str(node.get("Index Name", "")).lower() for node in nodes]
    for node in nodes:
        node_type = str(node.get("Node Type", "")).lower()
        index_name = str(node.get("Index Name", "")).lower()
        order_by = " ".join(str(item).lower() for item in node.get("Order By", []) or [])
        if node_type == "index scan" and (index_name.endswith("_hnsw_idx") or "<->" in order_by):
            return "hnsw"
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
    ef_search: int,
    analyze: bool,
) -> dict[str, object]:
    cur.execute(sql.SQL("SET hnsw.ef_search = {};").format(sql.Literal(max(1, int(ef_search)))))
    prefix = "EXPLAIN (ANALYZE, TIMING OFF, FORMAT JSON)" if analyze else "EXPLAIN (FORMAT JSON)"
    cur.execute(
        sql.SQL(
            """
            {} SELECT block_id
            FROM {}
            WHERE filter_bucket < %s
            ORDER BY vector <-> %s
            LIMIT %s;
            """
        ).format(sql.SQL(prefix), sql.Identifier(table_name)),
        [int(filter_threshold), str(query_vector), int(topk)],
    )
    payload = cur.fetchone()[0]
    return payload[0]


def _median_or_nan(values: Sequence[float]) -> float:
    cleaned = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.median(np.asarray(cleaned, dtype=np.float64))) if cleaned else float("nan")


def _mode_measure(
    cur,
    *,
    mode: str,
    table_name: str,
    queries: Sequence[str],
    topk: int,
    filter_threshold: int,
    ef_search: int,
    repeats: int,
) -> dict[str, object]:
    costs: list[float] = []
    times: list[float] = []
    plan_counts: dict[str, int] = {}
    for query_vector in queries:
        for _ in range(max(1, int(repeats))):
            _apply_mode_settings(cur, mode)
            result = _run_explain_json(
                cur,
                table_name=table_name,
                query_vector=query_vector,
                topk=int(topk),
                filter_threshold=int(filter_threshold),
                ef_search=int(ef_search),
                analyze=True,
            )
            plan_kind = _classify_json_plan(result["Plan"])
            plan_counts[plan_kind] = int(plan_counts.get(plan_kind, 0)) + 1
            costs.append(float(result["Plan"].get("Total Cost", float("nan"))))
            times.append(float(result.get("Execution Time", float("nan"))))
    sorted_counts = sorted(plan_counts.items(), key=lambda item: (-item[1], item[0]))
    dominant = sorted_counts[0][0] if sorted_counts else "none"
    return {
        "plan": dominant,
        "cost": _median_or_nan(costs),
        "ms": _median_or_nan(times),
        "counts": json.dumps(dict(sorted(plan_counts.items())), sort_keys=True),
    }


def _warmup_modes(
    cur,
    *,
    table_name: str,
    queries: Sequence[str],
    modes: Sequence[str],
    topk: int,
    filter_threshold: int,
    ef_search: int,
) -> None:
    if not queries:
        return
    query_vector = queries[0]
    for mode in modes:
        _apply_mode_settings(cur, mode)
        _run_explain_json(
            cur,
            table_name=table_name,
            query_vector=query_vector,
            topk=int(topk),
            filter_threshold=int(filter_threshold),
            ef_search=int(ef_search),
            analyze=True,
        )


def _rankdata(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    order = np.argsort(arr)
    ranks = np.empty(len(arr), dtype=np.float64)
    i = 0
    while i < len(arr):
        j = i + 1
        while j < len(arr) and arr[order[j]] == arr[order[i]]:
            j += 1
        rank = 0.5 * (i + j - 1) + 1.0
        for k in range(i, j):
            ranks[order[k]] = rank
        i = j
    return ranks


def _quality(actual: Sequence[float], pred: Sequence[float]) -> dict[str, float | None]:
    ya = np.asarray(actual, dtype=np.float64)
    yp = np.asarray(pred, dtype=np.float64)
    mask = np.isfinite(ya) & np.isfinite(yp)
    ya = ya[mask]
    yp = yp[mask]
    if len(ya) == 0:
        return {"r2": None, "pearson": None, "spearman": None, "rmse_ms": None, "mae_ms": None, "sample_count": 0}
    residual = ya - yp
    ss_res = float(np.sum(residual * residual))
    ss_tot = float(np.sum((ya - float(np.mean(ya))) ** 2))
    pearson = float(np.corrcoef(ya, yp)[0, 1]) if len(ya) >= 2 and float(np.std(ya)) > 0.0 and float(np.std(yp)) > 0.0 else None
    ry = _rankdata(ya)
    rp = _rankdata(yp)
    spearman = float(np.corrcoef(ry, rp)[0, 1]) if len(ya) >= 2 and float(np.std(ry)) > 0.0 and float(np.std(rp)) > 0.0 else None
    return {
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0.0 else None,
        "pearson": pearson,
        "spearman": spearman,
        "rmse_ms": float(math.sqrt(np.mean(residual * residual))),
        "mae_ms": float(np.mean(np.abs(residual))),
        "sample_count": int(len(ya)),
    }


def _linear_calibration_quality(costs: Sequence[float], times: Sequence[float]) -> dict[str, float | None]:
    x = np.asarray(costs, dtype=np.float64)
    y = np.asarray(times, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if len(x) < 2:
        return {"slope_ms_per_cost": None, "intercept_ms": None, **_quality(y, x)}
    design = np.column_stack([x, np.ones_like(x)])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    pred = design @ coef
    metrics = _quality(y, pred)
    return {"slope_ms_per_cost": float(coef[0]), "intercept_ms": float(coef[1]), **metrics}


def evaluate_pg_cost_model(args: argparse.Namespace) -> dict[str, object]:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    efs_model = _load_efs_model(Path(args.efs_model_json))
    n_values = parse_int_list(args.n_values)
    rho_values = parse_float_list(args.rho_values)
    modes = ["default", "hnsw", "seq", "filter"]
    rows: list[PgCostRow] = []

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

        rng = random.Random(int(args.seed))
        for n_value, table_name in sorted(tables.items()):
            queries = _load_query_vectors(cur, table_name, int(args.query_limit), int(args.query_offset))
            for rho in rho_values:
                base_ef = required_base_efs(
                    int(n_value),
                    int(args.topk),
                    float(args.target_recall),
                    float(efs_model["lambda0"]),
                    float(efs_model["lambda1"]),
                    float(efs_model["h"]),
                )
                ef_search = int(math.ceil(route_efs_from_base(int(n_value), float(rho), float(base_ef))))
                ef_search = max(1, min(int(args.max_ef_search), int(n_value), int(ef_search)))
                threshold = max(1, min(1000000, int(round(float(rho) * 1000000.0))))
                if bool(args.warmup):
                    warm_modes = list(modes)
                    rng.shuffle(warm_modes)
                    _warmup_modes(
                        cur,
                        table_name=table_name,
                        queries=queries,
                        modes=warm_modes,
                        topk=int(args.topk),
                        filter_threshold=int(threshold),
                        ef_search=int(ef_search),
                    )
                measurements = {}
                run_modes = list(modes)
                rng.shuffle(run_modes)
                for mode in run_modes:
                    measurements[mode] = _mode_measure(
                        cur,
                        mode=mode,
                        table_name=table_name,
                        queries=queries,
                        topk=int(args.topk),
                        filter_threshold=int(threshold),
                        ef_search=int(ef_search),
                        repeats=int(args.repeats),
                    )
                mode_to_plan = {"hnsw": "hnsw", "seq": "seq_scan", "filter": "filter_first_sort"}
                cost_candidates = {
                    mode_to_plan[mode]: float(measurements[mode]["cost"])
                    for mode in ("hnsw", "seq", "filter")
                    if math.isfinite(float(measurements[mode]["cost"]))
                }
                time_candidates = {
                    mode_to_plan[mode]: float(measurements[mode]["ms"])
                    for mode in ("hnsw", "seq", "filter")
                    if math.isfinite(float(measurements[mode]["ms"]))
                }
                pg_cost_best = min(cost_candidates, key=cost_candidates.get) if cost_candidates else "none"
                actual_best = min(time_candidates, key=time_candidates.get) if time_candidates else "none"
                default_plan = str(measurements["default"]["plan"])
                row = PgCostRow(
                    table_name=str(table_name),
                    table_vectors=int(n_value),
                    rho=float(rho),
                    filter_threshold=int(threshold),
                    topk=int(args.topk),
                    ef_search=int(ef_search),
                    base_ef=float(base_ef),
                    default_plan=default_plan,
                    default_cost=float(measurements["default"]["cost"]),
                    default_ms=float(measurements["default"]["ms"]),
                    default_plan_counts=str(measurements["default"]["counts"]),
                    hnsw_plan=str(measurements["hnsw"]["plan"]),
                    hnsw_cost=float(measurements["hnsw"]["cost"]),
                    hnsw_ms=float(measurements["hnsw"]["ms"]),
                    hnsw_plan_counts=str(measurements["hnsw"]["counts"]),
                    seq_plan=str(measurements["seq"]["plan"]),
                    seq_cost=float(measurements["seq"]["cost"]),
                    seq_ms=float(measurements["seq"]["ms"]),
                    seq_plan_counts=str(measurements["seq"]["counts"]),
                    filter_plan=str(measurements["filter"]["plan"]),
                    filter_cost=float(measurements["filter"]["cost"]),
                    filter_ms=float(measurements["filter"]["ms"]),
                    filter_plan_counts=str(measurements["filter"]["counts"]),
                    pg_cost_best=str(pg_cost_best),
                    actual_best=str(actual_best),
                    default_is_actual_best=bool(default_plan == actual_best),
                    pg_cost_best_is_actual_best=bool(pg_cost_best == actual_best),
                    default_uses_hnsw=bool(default_plan == "hnsw"),
                    hnsw_is_actual_best=bool(actual_best == "hnsw"),
                )
                rows.append(row)
                print(
                    f"[pg-cost] N={n_value}, rho={rho:g}, ef={ef_search}, "
                    f"default={row.default_plan}/{row.default_ms:.3f}ms, "
                    f"hnsw={row.hnsw_ms:.3f}ms, seq={row.seq_ms:.3f}ms, filter={row.filter_ms:.3f}ms, "
                    f"cost_best={row.pg_cost_best}, actual_best={row.actual_best}"
                )
    finally:
        try:
            _reset_plan_settings(cur)
        except Exception:
            pass
        cur.close()
        conn.close()

    default_cost_quality = _linear_calibration_quality([row.default_cost for row in rows], [row.default_ms for row in rows])
    hnsw_cost_quality = _linear_calibration_quality([row.hnsw_cost for row in rows], [row.hnsw_ms for row in rows])
    seq_cost_quality = _linear_calibration_quality([row.seq_cost for row in rows], [row.seq_ms for row in rows])
    filter_cost_quality = _linear_calibration_quality([row.filter_cost for row in rows], [row.filter_ms for row in rows])
    all_candidate_costs: list[float] = []
    all_candidate_times: list[float] = []
    for row in rows:
        for mode in ("hnsw", "seq", "filter"):
            all_candidate_costs.append(float(getattr(row, f"{mode}_cost")))
            all_candidate_times.append(float(getattr(row, f"{mode}_ms")))
    candidate_cost_quality = _linear_calibration_quality(all_candidate_costs, all_candidate_times)

    summary: dict[str, object] = {
        "settings": {
            "source_table": str(args.source_table),
            "table_prefix": str(args.table_prefix),
            "n_values": [int(v) for v in sorted(tables)] if rows else [int(v) for v in n_values],
            "rho_values": [float(v) for v in rho_values],
            "topk": int(args.topk),
            "target_recall": float(args.target_recall),
            "query_limit": int(args.query_limit),
            "repeats": int(args.repeats),
            "warmup": bool(args.warmup),
            "ensure_filter_index": bool(args.ensure_filter_index),
            "hnsw_m": int(args.hnsw_m),
            "hnsw_ef_construction": int(args.hnsw_ef_construction),
            "efs_model_json": str(args.efs_model_json),
        },
        "sample_count": int(len(rows)),
        "default_hnsw_rate": float(np.mean([row.default_uses_hnsw for row in rows])) if rows else None,
        "hnsw_actual_best_rate": float(np.mean([row.hnsw_is_actual_best for row in rows])) if rows else None,
        "default_actual_best_rate": float(np.mean([row.default_is_actual_best for row in rows])) if rows else None,
        "pg_cost_best_actual_best_rate": float(np.mean([row.pg_cost_best_is_actual_best for row in rows])) if rows else None,
        "cost_latency_quality": {
            "default_plan_cost_vs_default_latency": default_cost_quality,
            "hnsw_cost_vs_hnsw_latency": hnsw_cost_quality,
            "seq_cost_vs_seq_latency": seq_cost_quality,
            "filter_cost_vs_filter_latency": filter_cost_quality,
            "all_candidate_cost_vs_candidate_latency": candidate_cost_quality,
        },
        "plan_counts": {
            "default": dict(sorted({kind: sum(1 for row in rows if row.default_plan == kind) for kind in {row.default_plan for row in rows}}.items())),
            "actual_best": dict(sorted({kind: sum(1 for row in rows if row.actual_best == kind) for kind in {row.actual_best for row in rows}}.items())),
            "pg_cost_best": dict(sorted({kind: sum(1 for row in rows if row.pg_cost_best == kind) for kind in {row.pg_cost_best for row in rows}}.items())),
        },
    }

    raw_csv = output_dir / f"{args.tag}_raw.csv"
    summary_json = output_dir / f"{args.tag}_summary.json"
    report_md = output_dir / f"{args.tag}_report.md"
    _write_csv(raw_csv, rows, [field.name for field in PgCostRow.__dataclass_fields__.values()])
    _write_json(summary_json, {**summary, "raw_csv": str(raw_csv), "report": str(report_md)})
    _write_report(report_md, rows, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    print(f"[pg-cost] raw: {raw_csv}")
    print(f"[pg-cost] summary: {summary_json}")
    print(f"[pg-cost] report: {report_md}")
    return summary


def _write_report(path: Path, rows: Sequence[PgCostRow], summary: dict[str, object]) -> None:
    lines = [
        "# PostgreSQL Cost Model Evaluation",
        "",
        "This report compares PostgreSQL estimated cost with measured warm-cache latency on the same sample tables used by KMeans/SQUID latency training.",
        "",
        "## Summary",
        "",
        f"- samples: {summary.get('sample_count')}",
        f"- default_hnsw_rate: {summary.get('default_hnsw_rate')}",
        f"- hnsw_actual_best_rate: {summary.get('hnsw_actual_best_rate')}",
        f"- default_actual_best_rate: {summary.get('default_actual_best_rate')}",
        f"- pg_cost_best_actual_best_rate: {summary.get('pg_cost_best_actual_best_rate')}",
        "",
        "## Cost-Latency Quality",
        "",
    ]
    for name, metrics in summary.get("cost_latency_quality", {}).items():
        lines.append(
            f"- {name}: R2={metrics.get('r2')}, Pearson={metrics.get('pearson')}, Spearman={metrics.get('spearman')}, RMSE={metrics.get('rmse_ms')}, MAE={metrics.get('mae_ms')}, samples={metrics.get('sample_count')}"
        )
    lines.extend([
        "",
        "## Samples",
        "",
        "| N | rho | ef | default | default_ms | default_cost | hnsw_ms | hnsw_cost | seq_ms | seq_cost | filter_ms | filter_cost | cost_best | actual_best |",
        "|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ])
    for row in rows:
        lines.append(
            f"| {row.table_vectors} | {row.rho:g} | {row.ef_search} | {row.default_plan} | {row.default_ms:.6f} | {row.default_cost:.6f} | {row.hnsw_ms:.6f} | {row.hnsw_cost:.6f} | {row.seq_ms:.6f} | {row.seq_cost:.6f} | {row.filter_ms:.6f} | {row.filter_cost:.6f} | {row.pg_cost_best} | {row.actual_best} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate PostgreSQL estimated cost against measured latency for vector/filter queries.")
    parser.add_argument("--source-table", default="documentblocks")
    parser.add_argument("--table-prefix", default="kmeans_train_latency_hnsw")
    parser.add_argument("--n-values", default="10000,50000,100000,500000,1000000")
    parser.add_argument("--rho-values", default="1.0,0.1,0.05,0.01")
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--target-recall", type=float, default=0.99)
    parser.add_argument("--query-limit", type=int, default=3)
    parser.add_argument("--query-offset", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--max-ef-search", type=int, default=10000)
    parser.add_argument("--hnsw-m", type=int, default=16)
    parser.add_argument("--hnsw-ef-construction", type=int, default=64)
    parser.add_argument("--ensure-filter-index", action="store_true", default=True)
    parser.add_argument("--no-ensure-filter-index", action="store_false", dest="ensure_filter_index")
    parser.add_argument("--warmup", action="store_true", default=True)
    parser.add_argument("--no-warmup", action="store_false", dest="warmup")
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--efs-model-json", type=Path, default=RESULT_DIR / "hnsw_only_main_model.json")
    parser.add_argument("--output-dir", type=Path, default=RESULT_DIR)
    parser.add_argument("--tag", default="pg_cost_eval")
    return parser


def main() -> None:
    evaluate_pg_cost_model(build_arg_parser().parse_args())


if __name__ == "__main__":
    main()

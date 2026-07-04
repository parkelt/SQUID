from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
import sys
import time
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
from services.config import get_db_connection  # noqa: E402

RESULT_DIR = Path(__file__).resolve().parent / "result"


@dataclass(frozen=True)
class LatencySample:
    stage: str
    table_name: str
    table_vectors: int
    rho: float
    filter_threshold: int
    topk: int
    ef_search: int
    query_count: int
    fit_query_count: int
    avg_ms: float
    std_ms: float
    plan_kind_counts: str
    expected_plan_kind: str
    use_in_fit: bool
    log_n: float
    entry_work: float
    effective_work: float
    graph_work: float
    filter_work: float
    scan_n: float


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


def _ensure_sample_table(
    cur,
    *,
    source_table: str,
    table_name: str,
    table_vectors: int,
    rebuild: bool,
    build_hnsw: bool,
    build_filter_index: bool,
    hnsw_m: int,
    hnsw_ef_construction: int,
) -> None:
    if rebuild and _table_exists(cur, table_name):
        cur.execute(sql.SQL("DROP TABLE {};").format(sql.Identifier(table_name)))

    if not _table_exists(cur, table_name):
        print(f"[latency-fit] create sample table {table_name}, N={table_vectors}, hnsw={build_hnsw}")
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

    if build_filter_index:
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
            cur.execute(sql.SQL("CREATE INDEX {} ON {} (filter_bucket);").format(sql.Identifier(index_name), sql.Identifier(table_name)))

    if build_hnsw and not _hnsw_index_exists(cur, table_name):
        index_name = _safe_index_name(table_name)
        print(f"[latency-fit] build HNSW index {index_name} on {table_name}")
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
    cur.execute(sql.SQL("ANALYZE {};").format(sql.Identifier(table_name)))


def _reset_plan_settings(cur) -> None:
    cur.execute("SET enable_seqscan = on;")
    cur.execute("SET enable_indexscan = on;")
    cur.execute("SET enable_bitmapscan = on;")


def _force_seq_settings(cur) -> None:
    cur.execute("SET enable_seqscan = on;")
    cur.execute("SET enable_indexscan = off;")
    cur.execute("SET enable_bitmapscan = off;")


def _force_hnsw_settings(cur) -> None:
    cur.execute("SET enable_seqscan = off;")
    cur.execute("SET enable_indexscan = on;")
    cur.execute("SET enable_bitmapscan = off;")


def _classify_plan(lines: Iterable[str]) -> str:
    plan = "\n".join(str(line) for line in lines).lower()
    if "using" in plan and "hnsw" in plan and "index scan" in plan:
        return "hnsw"
    if "seq scan" in plan:
        return "seq_scan"
    if "filter_bucket" in plan and "sort key" in plan:
        return "filter_first_sort"
    if "index scan" in plan:
        return "other_index"
    return "other"


def _extract_execution_time_ms(lines: Iterable[str]) -> float:
    for line in lines:
        match = re.search(r"Execution Time:\s*([0-9.]+)\s*ms", str(line))
        if match:
            return float(match.group(1))
    raise RuntimeError("EXPLAIN ANALYZE output did not contain Execution Time")


def _explain_query(
    cur,
    table_name: str,
    *,
    query_vector: str,
    topk: int,
    filter_threshold: int,
    ef_search: int,
    analyze: bool,
) -> list[str]:
    cur.execute(sql.SQL("SET hnsw.ef_search = {};").format(sql.Literal(max(1, int(ef_search)))))
    prefix = "EXPLAIN (ANALYZE, TIMING OFF)" if analyze else "EXPLAIN"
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
    return [str(row[0]) for row in cur.fetchall()]


def _measure_sample(
    cur,
    *,
    stage: str,
    table_name: str,
    table_vectors: int,
    rho: float,
    topk: int,
    ef_search: int,
    queries: Sequence[str],
    expected_plan_kind: str,
    force_seq: bool,
    force_hnsw: bool,
    repeats: int,
    hnsw_m: int,
) -> LatencySample:
    threshold = max(1, min(1000000, int(round(float(rho) * 1000000.0))))
    timings: list[float] = []
    plan_counts: dict[str, int] = {}

    for qvec in queries:
        for _ in range(max(1, int(repeats))):
            if force_seq:
                _force_seq_settings(cur)
            elif force_hnsw:
                _force_hnsw_settings(cur)
            else:
                _reset_plan_settings(cur)
            rows = _explain_query(
                cur,
                table_name,
                query_vector=qvec,
                topk=int(topk),
                filter_threshold=int(threshold),
                ef_search=int(ef_search),
                analyze=True,
            )
            plan_kind = _classify_plan(rows)
            plan_counts[plan_kind] = int(plan_counts.get(plan_kind, 0)) + 1
            if plan_kind == expected_plan_kind:
                timings.append(_extract_execution_time_ms(rows))

    log_n = math.log2(float(max(1, int(table_vectors))) + 1.0)
    entry_m = max(2, int(hnsw_m))
    entry_work = float(entry_m) * math.log(float(max(2, int(table_vectors)))) / math.log(float(entry_m))
    selectivity = max(1e-12, min(1.0, float(rho)))
    partition_n = float(max(1, int(table_vectors)))
    ef_f = float(max(1, int(ef_search)))
    effective = min(partition_n, ef_f / selectivity) * log_n
    graph_work = min(partition_n, ef_f) * log_n
    filter_work = 0.0
    use_in_fit = len(timings) > 0
    return LatencySample(
        stage=str(stage),
        table_name=str(table_name),
        table_vectors=int(table_vectors),
        rho=float(rho),
        filter_threshold=int(threshold),
        topk=int(topk),
        ef_search=int(ef_search),
        query_count=int(len(queries) * max(1, int(repeats))),
        fit_query_count=int(len(timings)),
        # Keep the historical field name for downstream CSV/report readers, but
        # use the median as the representative latency to reduce timing noise.
        avg_ms=float(np.median(np.asarray(timings, dtype=np.float64))) if timings else float("nan"),
        std_ms=float(np.std(np.asarray(timings, dtype=np.float64))) if timings else float("nan"),
        plan_kind_counts=json.dumps(plan_counts, sort_keys=True),
        expected_plan_kind=str(expected_plan_kind),
        use_in_fit=bool(use_in_fit),
        log_n=float(log_n),
        entry_work=float(entry_work),
        effective_work=float(effective),
        graph_work=float(graph_work),
        filter_work=float(filter_work),
        scan_n=float(max(1, int(table_vectors))),
    )


def _fit_linear(x: Sequence[float], y: Sequence[float], *, nonnegative_slope: bool = False) -> tuple[float, float, dict[str, float | None]]:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if len(xa) < 2:
        raise RuntimeError("Need at least two points for linear fitting")
    design = np.column_stack([xa, np.ones_like(xa)])
    if nonnegative_slope:
        try:
            from scipy.optimize import lsq_linear

            result = lsq_linear(design, ya, bounds=([0.0, -np.inf], [np.inf, np.inf]), max_iter=10000)
            coef = np.asarray(result.x, dtype=np.float64)
        except Exception:
            coef, *_ = np.linalg.lstsq(design, ya, rcond=None)
            if float(coef[0]) < 0.0:
                coef[0] = 0.0
                coef[1] = float(np.mean(ya))
    else:
        coef, *_ = np.linalg.lstsq(design, ya, rcond=None)
    pred = design @ coef
    residual = ya - pred
    ss_res = float(np.sum(residual * residual))
    ss_tot = float(np.sum((ya - float(np.mean(ya))) ** 2))
    metrics = {
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0.0 else None,
        "rmse_ms": float(math.sqrt(np.mean(residual * residual))),
        "mae_ms": float(np.mean(np.abs(residual))),
        "sample_count": int(len(xa)),
    }
    return float(coef[0]), float(coef[1]), metrics


def _quality(actual: Sequence[float], pred: Sequence[float]) -> dict[str, float | None]:
    ya = np.asarray(actual, dtype=np.float64)
    yp = np.asarray(pred, dtype=np.float64)
    residual = ya - yp
    ss_res = float(np.sum(residual * residual))
    ss_tot = float(np.sum((ya - float(np.mean(ya))) ** 2))
    if len(ya) >= 2 and float(np.std(ya)) > 0.0 and float(np.std(yp)) > 0.0:
        pearson = float(np.corrcoef(ya, yp)[0, 1])
    else:
        pearson = None
    return {
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0.0 else None,
        "rmse_ms": float(math.sqrt(np.mean(residual * residual))) if len(ya) else None,
        "mae_ms": float(np.mean(np.abs(residual))) if len(ya) else None,
        "pearson": pearson,
        "sample_count": int(len(ya)),
    }



def _fit_design(
    design: np.ndarray,
    y: Sequence[float],
    *,
    lower: Sequence[float] | None = None,
    upper: Sequence[float] | None = None,
) -> tuple[np.ndarray, dict[str, float | None]]:
    ya = np.asarray(y, dtype=np.float64)
    matrix = np.asarray(design, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != len(ya):
        raise RuntimeError("Design matrix shape does not match target length")
    if matrix.shape[0] < matrix.shape[1]:
        raise RuntimeError("Need at least as many samples as fitted coefficients")
    if lower is not None or upper is not None:
        from scipy.optimize import lsq_linear

        lb = np.asarray(lower if lower is not None else [-np.inf] * matrix.shape[1], dtype=np.float64)
        ub = np.asarray(upper if upper is not None else [np.inf] * matrix.shape[1], dtype=np.float64)
        result = lsq_linear(matrix, ya, bounds=(lb, ub), max_iter=10000)
        coef = np.asarray(result.x, dtype=np.float64)
    else:
        coef, *_ = np.linalg.lstsq(matrix, ya, rcond=None)
    pred = matrix @ coef
    return coef, _quality(ya, pred)

def _load_efs_model(path: Path) -> dict[str, float]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        "h": float(payload["h"]),
        "lambda0": float(payload["lambda0"]),
        "lambda1": float(payload["lambda1"]),
        "target_recall": float(payload.get("target_recall", 0.99)),
    }


def fit_latency_cost(args: argparse.Namespace) -> dict[str, object]:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tag = str(args.tag)
    efs_model = _load_efs_model(Path(args.efs_model_json))

    rows: list[LatencySample] = []
    conn = get_db_connection()
    conn.autocommit = True
    cur = conn.cursor()
    try:
        hnsw_n_values = parse_int_list(args.hnsw_n_values)
        efs_sweep_n = max(1, int(args.efs_sweep_n))
        if efs_sweep_n not in hnsw_n_values:
            hnsw_n_values = sorted([*hnsw_n_values, efs_sweep_n])
        scan_n_values = parse_int_list(args.scan_n_values)
        rho_values = parse_float_list(args.rho_values)
        efs_sweep_values = parse_int_list(args.efs_sweep_values)

        hnsw_tables: dict[int, str] = {}
        for n_value in hnsw_n_values:
            table_name = f"{args.table_prefix}_{_safe_suffix(int(n_value))}"
            _ensure_sample_table(
                cur,
                source_table=str(args.source_table),
                table_name=table_name,
                table_vectors=int(n_value),
                rebuild=bool(args.rebuild),
                build_hnsw=True,
                build_filter_index=not bool(args.force_hnsw_training),
                hnsw_m=int(args.hnsw_m),
                hnsw_ef_construction=int(args.hnsw_ef_construction),
            )
            hnsw_tables[int(_table_count(cur, table_name))] = table_name

        scan_tables: dict[int, str] = {}
        for n_value in scan_n_values:
            table_name = f"{args.scan_table_prefix}_{_safe_suffix(int(n_value))}"
            _ensure_sample_table(
                cur,
                source_table=str(args.source_table),
                table_name=table_name,
                table_vectors=int(n_value),
                rebuild=bool(args.rebuild_scan),
                build_hnsw=False,
                build_filter_index=False,
                hnsw_m=int(args.hnsw_m),
                hnsw_ef_construction=int(args.hnsw_ef_construction),
            )
            scan_tables[int(_table_count(cur, table_name))] = table_name

        for n_value, table_name in sorted(hnsw_tables.items()):
            queries = _load_query_vectors(cur, table_name, int(args.query_limit), int(args.query_offset))
            row = _measure_sample(
                cur,
                stage="entry",
                table_name=table_name,
                table_vectors=int(n_value),
                rho=1.0,
                topk=1,
                ef_search=1,
                queries=queries,
                expected_plan_kind="hnsw",
                force_seq=False,
                force_hnsw=bool(args.force_hnsw_training),
                repeats=int(args.repeats),
                hnsw_m=int(args.hnsw_m),
            )
            rows.append(row)
            print(
                f"[latency-fit] entry N={n_value}, topk=1, ef=1, avg={row.avg_ms:.4f} ms, "
                f"fit={row.fit_query_count}/{row.query_count}, plans={row.plan_kind_counts}"
            )

        for n_value, table_name in sorted(hnsw_tables.items()):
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
                ef_star = int(math.ceil(route_efs_from_base(int(n_value), float(rho), float(base_ef))))
                ef_star = max(1, min(int(args.max_ef_search), int(n_value), int(ef_star)))
                row = _measure_sample(
                    cur,
                    stage="search",
                    table_name=table_name,
                    table_vectors=int(n_value),
                    rho=float(rho),
                    topk=int(args.topk),
                    ef_search=int(ef_star),
                    queries=queries,
                    expected_plan_kind="hnsw",
                    force_seq=False,
                    force_hnsw=bool(args.force_hnsw_training),
                    repeats=int(args.repeats),
                    hnsw_m=int(args.hnsw_m),
                )
                rows.append(row)
                print(
                    f"[latency-fit] search N={n_value}, rho={rho:g}, base_ef={base_ef:.2f}, ef={ef_star}, avg={row.avg_ms:.4f} ms, "
                    f"fit={row.fit_query_count}/{row.query_count}, plans={row.plan_kind_counts}"
                )

        if efs_sweep_n not in hnsw_tables:
            raise RuntimeError(f"efs_sweep_n={efs_sweep_n} was not materialized as an HNSW sample table")
        sweep_table = hnsw_tables[efs_sweep_n]
        sweep_queries = _load_query_vectors(cur, sweep_table, int(args.query_limit), int(args.query_offset))
        for ef_value in efs_sweep_values:
            ef_value = max(1, min(int(args.max_ef_search), int(efs_sweep_n), int(ef_value)))
            row = _measure_sample(
                cur,
                stage="efs_sweep",
                table_name=sweep_table,
                table_vectors=int(efs_sweep_n),
                rho=1.0,
                topk=int(args.topk),
                ef_search=int(ef_value),
                queries=sweep_queries,
                expected_plan_kind="hnsw",
                force_seq=False,
                force_hnsw=bool(args.force_hnsw_training),
                repeats=int(args.repeats),
                hnsw_m=int(args.hnsw_m),
            )
            rows.append(row)
            print(
                f"[latency-fit] efs_sweep N={efs_sweep_n}, rho=1, ef={ef_value}, avg={row.avg_ms:.4f} ms, "
                f"fit={row.fit_query_count}/{row.query_count}, plans={row.plan_kind_counts}"
            )

        for n_value, table_name in sorted(scan_tables.items()):
            queries = _load_query_vectors(cur, table_name, int(args.query_limit), int(args.query_offset))
            row = _measure_sample(
                cur,
                stage="scan",
                table_name=table_name,
                table_vectors=int(n_value),
                rho=1.0,
                topk=int(args.topk),
                ef_search=1,
                queries=queries,
                expected_plan_kind="seq_scan",
                force_seq=True,
                force_hnsw=False,
                repeats=int(args.repeats),
                hnsw_m=int(args.hnsw_m),
            )
            rows.append(row)
            print(
                f"[latency-fit] scan N={n_value}, avg={row.avg_ms:.4f} ms, "
                f"fit={row.fit_query_count}/{row.query_count}, plans={row.plan_kind_counts}"
            )
    finally:
        try:
            _reset_plan_settings(cur)
        except Exception:
            pass
        cur.close()
        conn.close()

    entry_rows = [row for row in rows if row.stage == "entry" and row.use_in_fit]
    search_rows = [row for row in rows if row.stage == "search" and row.use_in_fit]
    pure_search_rows = [row for row in search_rows if abs(float(row.rho) - 1.0) < 1e-12]
    efs_sweep_rows = [row for row in rows if row.stage == "efs_sweep" and row.use_in_fit]
    scan_rows = [row for row in rows if row.stage == "scan" and row.use_in_fit]
    if len(entry_rows) < 2:
        raise RuntimeError("Not enough HNSW entry samples. Check plan_kind_counts in the raw CSV.")
    if len(search_rows) < 2:
        raise RuntimeError("Not enough HNSW search samples. Check plan_kind_counts in the raw CSV.")
    if len(pure_search_rows) < 2:
        raise RuntimeError("Not enough pure rho=1 HNSW search samples for evaluation.")
    if len(efs_sweep_rows) < 2:
        raise RuntimeError("Not enough HNSW efs_sweep samples for the second-stage fit.")
    if len(scan_rows) < 2:
        raise RuntimeError("Not enough seq scan samples. Check plan_kind_counts in the raw CSV.")

    efs_sweep_y = [row.avg_ms for row in efs_sweep_rows]
    effective_coef, search_residual_metrics = _fit_design(
        np.column_stack([
            np.asarray([row.effective_work for row in efs_sweep_rows], dtype=np.float64),
            np.ones(len(efs_sweep_rows), dtype=np.float64),
        ]),
        efs_sweep_y,
        lower=[0.0, 0.0],
        upper=[np.inf, np.inf],
    )
    b, effective_intercept = [float(value) for value in effective_coef]
    graph_coef, graph_search_residual_metrics = _fit_design(
        np.column_stack([
            np.asarray([row.graph_work for row in efs_sweep_rows], dtype=np.float64),
            np.ones(len(efs_sweep_rows), dtype=np.float64),
        ]),
        efs_sweep_y,
        lower=[0.0, 0.0],
        upper=[np.inf, np.inf],
    )
    graph_b, graph_intercept = [float(value) for value in graph_coef]

    # The entry stage is measured with ef_search=1, so the search term still
    # contributes b*logN.  Estimate b from the fixed-N ef sweep first, subtract
    # that search component, then fit the continuous HNSW entry work:
    # entry_work = m * ln(N) / ln(m), with m fixed to 16.
    entry_targets = [row.avg_ms - float(graph_b) * row.graph_work for row in entry_rows]
    entry_coef, entry_metrics = _fit_design(
        np.column_stack([
            np.asarray([row.entry_work for row in entry_rows], dtype=np.float64),
            np.ones(len(entry_rows), dtype=np.float64),
        ]),
        entry_targets,
        lower=[0.0, 0.0],
        upper=[np.inf, np.inf],
    )
    a, graph_c = [float(value) for value in entry_coef]

    effective_entry_targets = [row.avg_ms - float(b) * row.effective_work for row in entry_rows]
    effective_entry_coef, effective_entry_metrics = _fit_design(
        np.column_stack([
            np.asarray([row.entry_work for row in entry_rows], dtype=np.float64),
            np.ones(len(entry_rows), dtype=np.float64),
        ]),
        effective_entry_targets,
        lower=[0.0, 0.0],
        upper=[np.inf, np.inf],
    )
    effective_a, effective_c = [float(value) for value in effective_entry_coef]
    c = float(effective_c)
    entry_slope = float(a)
    c1 = float(graph_c)
    graph_c_from_sweep = float(graph_intercept) - float(a) * float(np.mean(np.asarray([row.entry_work for row in efs_sweep_rows], dtype=np.float64)))
    effective_c_from_sweep = float(effective_intercept) - float(effective_a) * float(np.mean(np.asarray([row.entry_work for row in efs_sweep_rows], dtype=np.float64)))
    scan_design = np.column_stack([
        np.asarray([row.scan_n for row in scan_rows], dtype=np.float64),
        np.ones(len(scan_rows), dtype=np.float64),
    ])
    scan_coef, scan_metrics = _fit_design(
        scan_design,
        [row.avg_ms for row in scan_rows],
        lower=[0.0, 0.0],
        upper=[np.inf, np.inf],
    )
    s1, s2 = [float(value) for value in scan_coef]

    hnsw_pred = [float(effective_a) * row.entry_work + float(b) * row.effective_work + float(c) for row in search_rows]
    hnsw_metrics = _quality([row.avg_ms for row in search_rows], hnsw_pred)
    graph_two_stage_pred = [float(a) * row.entry_work + float(graph_b) * row.graph_work + float(graph_c) for row in search_rows]
    graph_two_stage_metrics = _quality([row.avg_ms for row in search_rows], graph_two_stage_pred)

    search_y = np.asarray([row.avg_ms for row in search_rows], dtype=np.float64)
    search_entry_work = np.asarray([row.entry_work for row in search_rows], dtype=np.float64)
    search_log_n = np.asarray([row.log_n for row in search_rows], dtype=np.float64)
    search_work = np.asarray([row.effective_work for row in search_rows], dtype=np.float64)
    search_graph_work = np.asarray([row.graph_work for row in search_rows], dtype=np.float64)
    search_filter_work = np.asarray([row.filter_work for row in search_rows], dtype=np.float64)
    search_inv_rho = np.asarray([1.0 / max(1e-12, row.rho) for row in search_rows], dtype=np.float64)

    joint_design = np.column_stack([search_log_n, search_work, np.ones_like(search_y)])
    joint_coef, *_ = np.linalg.lstsq(joint_design, search_y, rcond=None)
    joint_a, joint_b, joint_c = [float(value) for value in joint_coef]
    joint_pred = joint_design @ joint_coef
    joint_metrics = _quality(search_y, joint_pred)

    separated_design = np.column_stack([search_entry_work, search_graph_work, np.ones_like(search_y)])
    separated_coef, separated_metrics = _fit_design(
        separated_design,
        search_y,
        lower=[0.0, 0.0, 0.0],
        upper=[np.inf, np.inf, np.inf],
    )
    sep_a, sep_b, sep_c = [float(value) for value in separated_coef]
    sep_d = 0.0
    separated_pred = separated_design @ separated_coef

    augmented_design = np.column_stack([search_log_n, search_work, search_inv_rho, np.ones_like(search_y)])
    augmented_coef, *_ = np.linalg.lstsq(augmented_design, search_y, rcond=None)
    aug_a, aug_b, aug_d, aug_c = [float(value) for value in augmented_coef]
    augmented_pred = augmented_design @ augmented_coef
    augmented_metrics = _quality(search_y, augmented_pred)

    scan_pred = [float(s1) * row.scan_n + float(s2) for row in scan_rows]
    scan_total_metrics = _quality([row.avg_ms for row in scan_rows], scan_pred)

    summary: dict[str, object] = {
        "model": "Cost(N,rho)=min(s1*N+s2, a*entry_work+b*route_ef*log2(1+N)+c), entry_work=16*ln(N)/ln(16)",
        "efs_model": {
            "source": str(args.efs_model_json),
            **efs_model,
            "base_ef": "base_ef=ceil(k * lambda(N) * (R/(1-R))^(1/h)), route_ef=ceil(base_ef/rho), lambda(N)=lambda0+lambda1*log1p(N)",
        },
        "parameters": {
            "a": float(a),
            "b_graph": float(graph_b),
            "d_filter": 0.0,
            "c": float(graph_c),
            "s1": float(s1),
            "s2": float(s2),
        },
        "candidate_parameters": {
            "two_stage_routeef_graph_work": {
                "a": float(a),
                "b_graph": float(graph_b),
                "c": float(graph_c),
                "entry_slope_a_plus_b": float(entry_slope),
                "c1_entry": float(c1),
                "c2_search_fixed_n": float(graph_intercept),
                "c_from_fixed_n_sweep": float(graph_c_from_sweep),
            },
            "old_two_stage_effective_work": {
                "a": float(effective_a),
                "b": float(b),
                "c": float(c),
                "entry_slope_a_plus_b": float(entry_slope),
                "c1_entry": float(c1),
                "c2_search_fixed_n": float(effective_intercept),
                "c_from_fixed_n_sweep": float(effective_c_from_sweep),
            },
            "joint_old_same_form": {
                "a": float(joint_a),
                "b": float(joint_b),
                "c": float(joint_c),
            },
            "joint_old_with_inverse_selectivity": {
                "a": float(aug_a),
                "b": float(aug_b),
                "d_inverse_selectivity": float(aug_d),
                "c": float(aug_c),
            },
        },
        "fit_quality": {
            "entry": entry_metrics,
            "search_residual_effective_work": search_residual_metrics,
            "search_residual_routeef_graph_work": graph_search_residual_metrics,
            "two_stage_routeef_graph_work_on_search_samples": graph_two_stage_metrics,
            "old_two_stage_effective_work_on_search_samples": hnsw_metrics,
            "joint_old_same_form_on_search_samples": joint_metrics,
            "separated_graph_filter_on_search_samples": separated_metrics,
            "joint_old_with_inverse_selectivity_on_search_samples": augmented_metrics,
            "scan": scan_total_metrics,
        },
        "sample_counts": {
            "entry_used": int(len(entry_rows)),
            "search_used": int(len(search_rows)),
            "pure_search_used": int(len(pure_search_rows)),
            "efs_sweep_used": int(len(efs_sweep_rows)),
            "scan_used": int(len(scan_rows)),
            "all_rows": int(len(rows)),
        },
        "settings": {
            "source_table": str(args.source_table),
            "hnsw_n_values": [int(v) for v in sorted(hnsw_tables)],
            "scan_n_values": [int(v) for v in sorted(scan_tables)],
            "rho_values": [float(v) for v in rho_values],
            "efs_sweep_n": int(efs_sweep_n),
            "efs_sweep_values": [int(v) for v in efs_sweep_values],
            "topk": int(args.topk),
            "target_recall": float(args.target_recall),
            "query_limit": int(args.query_limit),
            "repeats": int(args.repeats),
            "latency_statistic": "median",
            "entry_work": "continuous_hnsw_entry_work=m*ln(N)/ln(m)",
            "entry_work_m": int(args.hnsw_m),
            "hnsw_m": int(args.hnsw_m),
            "hnsw_ef_construction": int(args.hnsw_ef_construction),
            "force_hnsw_training": bool(args.force_hnsw_training),
        },
    }

    raw_csv = output_dir / f"{tag}_raw.csv"
    prediction_csv = output_dir / f"{tag}_predictions.csv"
    model_json = output_dir / f"{tag}_model.json"
    report_md = output_dir / f"{tag}_report.md"
    _write_csv(raw_csv, rows, [field.name for field in LatencySample.__dataclass_fields__.values()])
    _write_prediction_csv(
        prediction_csv,
        rows,
        separated_graph_filter=(float(a), float(graph_b), 0.0, float(graph_c)),
        two_stage=(float(a), float(b), float(c)),
        joint_same_form=(float(joint_a), float(joint_b), float(joint_c)),
        joint_with_inverse_selectivity=(float(aug_a), float(aug_b), float(aug_d), float(aug_c)),
        scan_params=(float(s1), float(s2)),
    )
    _write_json(model_json, {**summary, "raw_csv": str(raw_csv), "prediction_csv": str(prediction_csv), "report": str(report_md)})
    _write_report(report_md, rows, summary)

    print("[latency-fit] final model")
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"[latency-fit] raw: {raw_csv}")
    print(f"[latency-fit] model: {model_json}")
    print(f"[latency-fit] report: {report_md}")
    return summary



def _write_report(path: Path, rows: Sequence[LatencySample], summary: dict[str, object]) -> None:
    params = summary["parameters"]
    candidates = summary.get("candidate_parameters", {})
    quality = summary["fit_quality"]
    lines = [
        "# KMeans Latency Cost Fit",
        "",
        "Final Cost Model:",
        "",
        "`Cost(N,rho)=min(s1*N+s2, a*entry_work+b*route_ef*log2(1+N)+c), entry_work=16*ln(N)/ln(16)`",
        "",
        "The HNSW part is trained only from samples whose PostgreSQL plan is classified as `hnsw`. The scan part is trained only from samples whose measured plan is classified as `seq_scan`.",
        "",
        "## Parameters",
        "",
        f"- a: {float(params['a']):.10g}",
        f"- b_graph: {float(params['b_graph']):.10g}",
        f"- d_filter: {float(params['d_filter']):.10g}",
        f"- c: {float(params['c']):.10g}",
        f"- s1: {float(params['s1']):.10g}",
        f"- s2: {float(params['s2']):.10g}",
        "",
        "## Candidate Parameters",
        "",
    ]
    for name, item in candidates.items():
        formatted = ", ".join(f"{key}={float(value):.10g}" for key, value in item.items())
        lines.append(f"- {name}: {formatted}")
    lines.extend(["", "## Fit Quality", ""])
    for name, item in quality.items():
        lines.append(
            f"- {name}: R2={item.get('r2')}, RMSE={item.get('rmse_ms')}, MAE={item.get('mae_ms')}, samples={item.get('sample_count')}"
        )
    lines.extend(
        [
            "",
            "## Samples",
            "",
            "| stage | N | rho | route_ef | graph_work | filter_work | median_ms | fit/total | plans | used |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|",
        ]
    )
    for row in rows:
        lines.append(
            f"| {row.stage} | {row.table_vectors} | {row.rho:g} | {row.ef_search} | {row.graph_work:.6f} | {row.filter_work:.6f} | {row.avg_ms:.6f} | {row.fit_query_count}/{row.query_count} | `{row.plan_kind_counts}` | {int(row.use_in_fit)} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_prediction_csv(
    path: Path,
    rows: Sequence[LatencySample],
    *,
    separated_graph_filter: tuple[float, float, float, float],
    two_stage: tuple[float, float, float],
    joint_same_form: tuple[float, float, float],
    joint_with_inverse_selectivity: tuple[float, float, float, float],
    scan_params: tuple[float, float],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "stage",
        "table_vectors",
        "rho",
        "ef_search",
        "avg_ms",
        "std_ms",
        "use_in_fit",
        "entry_work",
        "graph_work",
        "filter_work",
        "separated_graph_filter_pred_ms",
        "separated_graph_filter_residual_ms",
        "two_stage_pred_ms",
        "two_stage_residual_ms",
        "joint_same_form_pred_ms",
        "joint_same_form_residual_ms",
        "joint_inverse_selectivity_pred_ms",
        "joint_inverse_selectivity_residual_ms",
        "scan_pred_ms",
        "scan_residual_ms",
        "plan_kind_counts",
    ]
    sa, sb, sd, sc = separated_graph_filter
    a, b, c = two_stage
    ja, jb, jc = joint_same_form
    aa, ab, ad, ac = joint_with_inverse_selectivity
    s1, s2 = scan_params
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            actual = float(row.avg_ms) if math.isfinite(float(row.avg_ms)) else float("nan")
            separated_pred = float(sa) * row.entry_work + float(sb) * row.graph_work + float(sc)
            two_pred = float(a) * row.entry_work + float(b) * row.effective_work + float(c)
            joint_pred = float(ja) * row.log_n + float(jb) * row.effective_work + float(jc)
            inv_pred = float(aa) * row.log_n + float(ab) * row.effective_work + float(ad) / max(1e-12, row.rho) + float(ac)
            scan_pred = float(s1) * row.scan_n + float(s2)
            writer.writerow(
                {
                    "stage": row.stage,
                    "table_vectors": row.table_vectors,
                    "rho": row.rho,
                    "ef_search": row.ef_search,
                    "avg_ms": row.avg_ms,
                    "std_ms": row.std_ms,
                    "use_in_fit": row.use_in_fit,
                    "entry_work": row.entry_work,
                    "graph_work": row.graph_work,
                    "filter_work": row.filter_work,
                    "separated_graph_filter_pred_ms": separated_pred,
                    "separated_graph_filter_residual_ms": actual - separated_pred if math.isfinite(actual) else float("nan"),
                    "two_stage_pred_ms": two_pred,
                    "two_stage_residual_ms": actual - two_pred if math.isfinite(actual) else float("nan"),
                    "joint_same_form_pred_ms": joint_pred,
                    "joint_same_form_residual_ms": actual - joint_pred if math.isfinite(actual) else float("nan"),
                    "joint_inverse_selectivity_pred_ms": inv_pred,
                    "joint_inverse_selectivity_residual_ms": actual - inv_pred if math.isfinite(actual) else float("nan"),
                    "scan_pred_ms": scan_pred,
                    "scan_residual_ms": actual - scan_pred if math.isfinite(actual) else float("nan"),
                    "plan_kind_counts": row.plan_kind_counts,
                }
            )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fit the KMeans/SQUID latency Cost Model with PG plan-aware samples.")
    parser.add_argument("--source-table", default="documentblocks")
    parser.add_argument("--table-prefix", default="kmeans_train_latency_hnsw")
    parser.add_argument("--scan-table-prefix", default="kmeans_train_latency_scan")
    parser.add_argument("--hnsw-n-values", default="10000,20000,50000,100000,200000,500000,1000000")
    parser.add_argument("--scan-n-values", default="200,500,1000,2000,5000")
    parser.add_argument("--rho-values", default="1.0,0.5,0.2,0.1,0.05,0.02,0.01")
    parser.add_argument("--efs-sweep-n", type=int, default=100000)
    parser.add_argument("--efs-sweep-values", default="10,20,40,80,160,320,640,1000,2000,4000")
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--target-recall", type=float, default=0.99)
    parser.add_argument("--query-limit", type=int, default=10)
    parser.add_argument("--query-offset", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--max-ef-search", type=int, default=10000)
    parser.add_argument("--hnsw-m", type=int, default=16)
    parser.add_argument("--hnsw-ef-construction", type=int, default=64)
    parser.add_argument(
        "--force-hnsw-training",
        action="store_true",
        help="Force HNSW path for HNSW latency samples; samples are still kept only when EXPLAIN ANALYZE is classified as hnsw.",
    )
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--rebuild-scan", action="store_true")
    parser.add_argument(
        "--efs-model-json",
        type=Path,
        default=RESULT_DIR / "hnsw_only_main_model.json",
        help="Fitted ef_search-recall model JSON.",
    )
    parser.add_argument("--output-dir", type=Path, default=RESULT_DIR)
    parser.add_argument("--tag", default="latency_cost")
    return parser


def main() -> None:
    fit_latency_cost(build_arg_parser().parse_args())


if __name__ == "__main__":
    main()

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
from scipy.optimize import curve_fit

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from services.config import get_db_connection, get_maintenance_settings  # noqa: E402

RESULT_DIR = Path(__file__).resolve().parent / "result"


@dataclass(frozen=True)
class RecallSample:
    table_name: str
    table_vectors: int
    rho: float
    filter_threshold: int
    topk: int
    ef_search: int
    x: float
    recall: float
    query_count: int
    avg_hnsw_ms: float
    avg_exact_ms: float
    avg_returned_rows: float
    plan_kind: str
    use_in_fit: bool


@dataclass(frozen=True)
class PerNFit:
    table_vectors: int
    n_points: int
    h_free: float
    lambda_free: float
    r2_free: float | None
    rmse_free: float
    mae_free: float
    h_fixed: float
    lambda_fixed: float
    r2_fixed: float | None
    rmse_fixed: float
    mae_fixed: float


def parse_int_list(raw: str | Iterable[int]) -> list[int]:
    values = [int(part.strip()) for part in raw.split(",") if part.strip()] if isinstance(raw, str) else [int(v) for v in raw]
    return sorted(dict.fromkeys(v for v in values if v > 0))


def parse_float_list(raw: str | Iterable[float]) -> list[float]:
    values = [float(part.strip()) for part in raw.split(",") if part.strip()] if isinstance(raw, str) else [float(v) for v in raw]
    return sorted(dict.fromkeys(v for v in values if 0.0 < v <= 1.0), reverse=True)


def _safe_suffix(value: object) -> str:
    return re.sub(r"[^a-zA-Z0-9_]+", "_", str(value)).strip("_")


def _safe_index_name(table_name: str) -> str:
    normalized = re.sub(r"[^a-zA-Z0-9_]+", "_", table_name).strip("_").lower()
    return f"{normalized[:45]}_hnsw_idx"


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


def _table_exists(cur, table_name: str) -> bool:
    cur.execute(
        """
        SELECT 1
        FROM information_schema.tables
        WHERE table_schema = current_schema()
          AND table_name = %s
        LIMIT 1;
        """,
        [str(table_name)],
    )
    return cur.fetchone() is not None


def _table_count(cur, table_name: str) -> int:
    cur.execute(sql.SQL("SELECT COUNT(*) FROM {};").format(sql.Identifier(table_name)))
    return int(cur.fetchone()[0])


def _hnsw_index_exists(cur, table_name: str) -> bool:
    cur.execute(
        """
        SELECT 1
        FROM pg_indexes
        WHERE schemaname = current_schema()
          AND tablename = %s
          AND indexdef ILIKE '%%USING hnsw%%'
          AND indexdef ILIKE '%%vector%%'
        LIMIT 1;
        """,
        [str(table_name)],
    )
    return cur.fetchone() is not None


def _configure_index_build(cur) -> None:
    settings = get_maintenance_settings()
    for command in (
        sql.SQL("SET maintenance_work_mem = {};").format(sql.Literal(f"{settings['maintenance_work_mem_gb']}GB")),
        sql.SQL("SET max_parallel_maintenance_workers = {};").format(sql.Literal(int(settings["max_parallel_maintenance_workers"]))),
    ):
        try:
            cur.execute(command)
        except Exception:
            cur.connection.rollback()


def _ensure_sample_table(
    cur,
    *,
    source_table: str,
    table_name: str,
    table_vectors: int,
    rebuild: bool,
    hnsw_m: int,
    hnsw_ef_construction: int,
) -> None:
    if rebuild and _table_exists(cur, table_name):
        cur.execute(sql.SQL("DROP TABLE {};").format(sql.Identifier(table_name)))

    if not _table_exists(cur, table_name):
        print(f"[efs-fit] create sample table {table_name}, N={table_vectors}")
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
        cur.execute(sql.SQL("ALTER TABLE {} ADD PRIMARY KEY (block_id);").format(sql.Identifier(table_name)))
        cur.execute(sql.SQL("CREATE INDEX ON {} (filter_bucket);").format(sql.Identifier(table_name)))

    actual = _table_count(cur, table_name)
    if actual < int(table_vectors):
        raise RuntimeError(f"{table_name} has only {actual} rows, expected {table_vectors}")

    if not _hnsw_index_exists(cur, table_name):
        index_name = _safe_index_name(table_name)
        print(f"[efs-fit] build HNSW index {index_name} on {table_name}")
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


def _query_block_ids(cur, table_name: str, query_vector: str, topk: int, filter_threshold: int, *, exact: bool, ef_search: int | None = None) -> list[int]:
    if exact:
        cur.execute("SET enable_indexscan = off;")
        cur.execute("SET enable_bitmapscan = off;")
        cur.execute("SET enable_seqscan = on;")
    else:
        cur.execute("SET enable_indexscan = on;")
        cur.execute("SET enable_bitmapscan = off;")
        cur.execute("SET enable_seqscan = off;")
        cur.execute(sql.SQL("SET hnsw.ef_search = {};").format(sql.Literal(int(ef_search or 40))))

    cur.execute(
        sql.SQL(
            """
            SELECT block_id
            FROM {}
            WHERE filter_bucket < %s
            ORDER BY vector <-> %s
            LIMIT %s;
            """
        ).format(sql.Identifier(table_name)),
        [int(filter_threshold), query_vector, int(topk)],
    )
    return [int(row[0]) for row in cur.fetchall()]


def _classify_plan(lines: list[str]) -> str:
    plan = "\n".join(lines).lower()
    if "using" in plan and "hnsw" in plan and "index scan" in plan:
        return "hnsw"
    if "seq scan" in plan:
        return "seq_scan"
    if "filter_bucket" in plan and "sort key" in plan:
        return "filter_first_sort"
    if "index scan" in plan:
        return "other_index"
    return "other"


def _query_plan_kind(cur, table_name: str, query_vector: str, topk: int, filter_threshold: int, ef_search: int) -> str:
    cur.execute("SET enable_indexscan = on;")
    cur.execute("SET enable_bitmapscan = off;")
    cur.execute("SET enable_seqscan = off;")
    cur.execute(sql.SQL("SET hnsw.ef_search = {};").format(sql.Literal(int(ef_search))))
    cur.execute(
        sql.SQL(
            """
            EXPLAIN SELECT block_id
            FROM {}
            WHERE filter_bucket < %s
            ORDER BY vector <-> %s
            LIMIT %s;
            """
        ).format(sql.Identifier(table_name)),
        [int(filter_threshold), query_vector, int(topk)],
    )
    return _classify_plan([str(row[0]) for row in cur.fetchall()])


def collect_recall_samples(
    *,
    source_table: str,
    n_values: Sequence[int],
    rho_values: Sequence[float],
    ef_values: Sequence[int],
    topk: int,
    query_limit: int,
    query_offset: int,
    table_prefix: str,
    rebuild: bool,
    hnsw_m: int,
    hnsw_ef_construction: int,
) -> list[RecallSample]:
    rows: list[RecallSample] = []
    conn = get_db_connection()
    conn.autocommit = True
    cur = conn.cursor()
    try:
        for n_value in n_values:
            table_name = f"{table_prefix}_{_safe_suffix(int(n_value))}"
            _ensure_sample_table(
                cur,
                source_table=source_table,
                table_name=table_name,
                table_vectors=int(n_value),
                rebuild=bool(rebuild),
                hnsw_m=int(hnsw_m),
                hnsw_ef_construction=int(hnsw_ef_construction),
            )
            actual_n = _table_count(cur, table_name)
            queries = _load_query_vectors(cur, table_name, int(query_limit), int(query_offset))
            print(f"[efs-fit] N={actual_n}, queries={len(queries)}, rho={list(rho_values)}, ef={list(ef_values)}")

            for rho in rho_values:
                threshold = max(1, min(1000000, int(round(float(rho) * 1000000.0))))
                exact_sets: list[set[int]] = []
                exact_elapsed = 0.0
                for idx, qvec in enumerate(queries, start=1):
                    started = time.perf_counter()
                    exact = _query_block_ids(cur, table_name, qvec, int(topk), threshold, exact=True)
                    exact_elapsed += time.perf_counter() - started
                    exact_sets.append(set(exact))
                    if idx % 10 == 0 or idx == len(queries):
                        print(f"[efs-fit] exact N={actual_n}, rho={rho:g}, {idx}/{len(queries)}")
                avg_exact_ms = 1000.0 * exact_elapsed / max(1, len(queries))

                for ef_search in ef_values:
                    plan_kind = _query_plan_kind(cur, table_name, queries[0], int(topk), threshold, int(ef_search))
                    use_in_fit = plan_kind == "hnsw"
                    hnsw_elapsed = 0.0
                    total_recall = 0.0
                    total_rows = 0
                    for idx, qvec in enumerate(queries):
                        started = time.perf_counter()
                        approx = _query_block_ids(cur, table_name, qvec, int(topk), threshold, exact=False, ef_search=int(ef_search))
                        hnsw_elapsed += time.perf_counter() - started
                        exact = exact_sets[idx]
                        total_rows += len(approx)
                        total_recall += len(set(approx) & exact) / max(1, len(exact))
                    recall = total_recall / max(1, len(queries))
                    sample = RecallSample(
                        table_name=table_name,
                        table_vectors=int(actual_n),
                        rho=float(rho),
                        filter_threshold=int(threshold),
                        topk=int(topk),
                        ef_search=int(ef_search),
                        x=float(ef_search) * float(rho) / max(1.0, float(topk)),
                        recall=float(recall),
                        query_count=int(len(queries)),
                        avg_hnsw_ms=1000.0 * hnsw_elapsed / max(1, len(queries)),
                        avg_exact_ms=float(avg_exact_ms),
                        avg_returned_rows=float(total_rows) / max(1, len(queries)),
                        plan_kind=str(plan_kind),
                        use_in_fit=bool(use_in_fit),
                    )
                    rows.append(sample)
                    print(f"[efs-fit] N={sample.table_vectors}, rho={sample.rho:g}, ef={sample.ef_search}, x={sample.x:.4f}, recall={sample.recall:.4f}, plan={sample.plan_kind}, fit={sample.use_in_fit}")
        return rows
    finally:
        try:
            cur.execute("SET enable_seqscan = on;")
            cur.execute("SET enable_indexscan = on;")
            cur.execute("SET enable_bitmapscan = on;")
        except Exception:
            pass
        cur.close()
        conn.close()


def hill_curve(x: np.ndarray, lam: float, h: float) -> np.ndarray:
    x = np.maximum(np.asarray(x, dtype=np.float64), 1e-12)
    lam = max(float(lam), 1e-12)
    h = max(float(h), 1e-12)
    xp = np.power(x, h)
    lp = lam ** h
    return xp / (lp + xp)


def _quality(y: np.ndarray, pred: np.ndarray) -> tuple[float | None, float, float]:
    pred = np.clip(pred, 0.0, 1.0)
    residual = y - pred
    rmse = float(math.sqrt(np.mean(residual * residual)))
    mae = float(np.mean(np.abs(residual)))
    ss_res = float(np.sum(residual * residual))
    ss_tot = float(np.sum((y - float(np.mean(y))) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0.0 else None
    return r2, rmse, mae


def fit_per_n_free(rows: Sequence[RecallSample]) -> dict[int, tuple[float, float, float | None, float, float]]:
    result: dict[int, tuple[float, float, float | None, float, float]] = {}
    for n_value in sorted({int(row.table_vectors) for row in rows}):
        group = [row for row in rows if int(row.table_vectors) == int(n_value) and row.x > 0.0 and row.use_in_fit]
        if len(group) < 4:
            continue
        x = np.asarray([row.x for row in group], dtype=np.float64)
        y = np.asarray([min(0.999999, max(1e-6, row.recall)) for row in group], dtype=np.float64)
        try:
            params, _ = curve_fit(
                lambda xs, lam, h: hill_curve(xs, lam, h),
                x,
                y,
                p0=np.asarray([max(1e-3, float(np.median(x))), 1.0], dtype=np.float64),
                bounds=([1e-9, 0.05], [1e6, 20.0]),
                maxfev=50000,
            )
            pred = hill_curve(x, float(params[0]), float(params[1]))
            r2, rmse, mae = _quality(y, pred)
            result[int(n_value)] = (float(params[1]), float(params[0]), r2, rmse, mae)
        except Exception as exc:
            print(f"[efs-fit] per-N free fit failed: N={n_value}, error={exc}")
    return result


def fit_lambda_for_fixed_h(rows: Sequence[RecallSample], h: float) -> dict[int, tuple[float, float | None, float, float]]:
    result: dict[int, tuple[float, float | None, float, float]] = {}
    for n_value in sorted({int(row.table_vectors) for row in rows}):
        group = [row for row in rows if int(row.table_vectors) == int(n_value) and row.x > 0.0 and row.use_in_fit]
        if len(group) < 4:
            continue
        x = np.asarray([row.x for row in group], dtype=np.float64)
        y = np.asarray([min(0.999999, max(1e-6, row.recall)) for row in group], dtype=np.float64)
        try:
            params, _ = curve_fit(
                lambda xs, lam: hill_curve(xs, lam, float(h)),
                x,
                y,
                p0=np.asarray([max(1e-3, float(np.median(x)))], dtype=np.float64),
                bounds=([1e-9], [1e6]),
                maxfev=50000,
            )
            lam = float(params[0])
            pred = hill_curve(x, lam, float(h))
            r2, rmse, mae = _quality(y, pred)
            result[int(n_value)] = (lam, r2, rmse, mae)
        except Exception as exc:
            print(f"[efs-fit] fixed-h lambda fit failed: N={n_value}, error={exc}")
    return result


def fit_lambda_of_n(lambda_by_n: dict[int, tuple[float, float | None, float, float]]) -> tuple[float, float, float | None, float, float]:
    n_values = np.asarray(sorted(lambda_by_n), dtype=np.float64)
    lambdas = np.asarray([float(lambda_by_n[int(n)][0]) for n in n_values], dtype=np.float64)
    x = np.log1p(n_values)
    if len(x) < 2:
        lam0 = float(lambdas[0]) if len(lambdas) else 1.0
        pred = np.full_like(lambdas, lam0)
        r2, rmse, mae = _quality(lambdas, pred) if len(lambdas) else (None, 0.0, 0.0)
        return lam0, 0.0, r2, rmse, mae
    coeff = np.polyfit(x, lambdas, deg=1)
    lambda1 = float(coeff[0])
    lambda0 = float(coeff[1])
    pred = lambda0 + lambda1 * x
    r2, rmse, mae = _quality(lambdas, pred)
    return lambda0, lambda1, r2, rmse, mae


def required_base_efs(n: int, topk: int, target_recall: float, lambda0: float, lambda1: float, h: float) -> float:
    target = max(1e-6, min(0.999999, float(target_recall)))
    lam_n = max(1e-12, float(lambda0) + float(lambda1) * math.log1p(max(1, int(n))))
    x = lam_n * ((target / (1.0 - target)) ** (1.0 / max(1e-12, float(h))))
    return float(min(max(1, int(n)), max(float(topk), float(topk) * x)))


def route_efs_from_base(n: int, rho: float, base_ef: float) -> float:
    selectivity = max(1e-12, min(1.0, float(rho)))
    return float(min(max(1, int(n)), max(1.0, float(base_ef) / selectivity)))


def required_efs(n: int, rho: float, topk: int, target_recall: float, lambda0: float, lambda1: float, h: float) -> float:
    del rho
    return required_base_efs(n, topk, target_recall, lambda0, lambda1, h)


def fit_efs_model(rows: Sequence[RecallSample], *, target_recall: float) -> tuple[list[PerNFit], dict[str, object]]:
    free = fit_per_n_free(rows)
    if not free:
        raise RuntimeError("No per-N Hill fits were produced")
    h_values = [float(item[0]) for item in free.values() if math.isfinite(float(item[0]))]
    global_h = float(np.median(np.asarray(h_values, dtype=np.float64))) if h_values else 1.0
    fixed = fit_lambda_for_fixed_h(rows, global_h)
    lambda0, lambda1, lambda_n_r2, lambda_n_rmse, lambda_n_mae = fit_lambda_of_n(fixed)

    per_n_rows: list[PerNFit] = []
    for n_value in sorted(free):
        h_free, lambda_free, r2_free, rmse_free, mae_free = free[n_value]
        lambda_fixed, r2_fixed, rmse_fixed, mae_fixed = fixed.get(n_value, (float("nan"), None, float("nan"), float("nan")))
        count = sum(1 for row in rows if int(row.table_vectors) == int(n_value))
        per_n_rows.append(
            PerNFit(
                table_vectors=int(n_value),
                n_points=int(count),
                h_free=float(h_free),
                lambda_free=float(lambda_free),
                r2_free=r2_free,
                rmse_free=float(rmse_free),
                mae_free=float(mae_free),
                h_fixed=float(global_h),
                lambda_fixed=float(lambda_fixed),
                r2_fixed=r2_fixed,
                rmse_fixed=float(rmse_fixed),
                mae_fixed=float(mae_fixed),
            )
        )

    all_x = np.asarray([row.x for row in rows if row.x > 0.0 and row.use_in_fit], dtype=np.float64)
    all_y = np.asarray([min(0.999999, max(1e-6, row.recall)) for row in rows if row.x > 0.0 and row.use_in_fit], dtype=np.float64)
    pred = []
    for row in [row for row in rows if row.x > 0.0 and row.use_in_fit]:
        lam_n = max(1e-12, lambda0 + lambda1 * math.log1p(int(row.table_vectors)))
        pred.append(float(hill_curve(np.asarray([row.x], dtype=np.float64), lam_n, global_h)[0]))
    global_r2, global_rmse, global_mae = _quality(all_y, np.asarray(pred, dtype=np.float64)) if len(all_y) else (None, 0.0, 0.0)

    summary = {
        "model": "Recall = x^h / (lambda(N)^h + x^h), x = ef_search * rho / k, lambda(N)=lambda0+lambda1*log1p(N)",
        "target_recall": float(target_recall),
        "h": float(global_h),
        "lambda0": float(lambda0),
        "lambda1": float(lambda1),
        "lambda_of_n_fit": {"r2": lambda_n_r2, "rmse": float(lambda_n_rmse), "mae": float(lambda_n_mae)},
        "global_recall_fit": {"r2": global_r2, "rmse": float(global_rmse), "mae": float(global_mae)},
        "per_n_count": int(len(per_n_rows)),
        "sample_count": int(len(rows)),
        "fit_sample_count": int(sum(1 for row in rows if row.use_in_fit)),
        "plan_kind_counts": {kind: int(sum(1 for row in rows if row.plan_kind == kind)) for kind in sorted({row.plan_kind for row in rows})},
    }
    return per_n_rows, summary


def _plot(output_dir: Path, tag: str, rows: Sequence[RecallSample], per_n: Sequence[PerNFit], summary: dict[str, object]) -> list[str]:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[efs-fit] skip plots: {exc}")
        return []
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    h = float(summary["h"])
    lambda0 = float(summary["lambda0"])
    lambda1 = float(summary["lambda1"])

    for n_value in sorted({int(row.table_vectors) for row in rows}):
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        selected = [row for row in rows if int(row.table_vectors) == int(n_value)]
        for rho in sorted({float(row.rho) for row in selected}, reverse=True):
            group = sorted([row for row in selected if float(row.rho) == rho], key=lambda item: item.ef_search)
            ax.plot([row.ef_search for row in group], [row.recall for row in group], marker="o", label=f"rho={rho:g}")
        ax.set_xscale("log", base=2)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("ef_search")
        ax.set_ylabel(f"Recall@{selected[0].topk if selected else 10}")
        ax.set_title(f"Recall vs ef_search, N={n_value}")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8, ncol=2)
        path = output_dir / f"{tag}_N{n_value}_recall_vs_efs.png"
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
        paths.append(str(path))

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for n_value in sorted({int(row.table_vectors) for row in rows}):
        group = sorted([row for row in rows if int(row.table_vectors) == int(n_value)], key=lambda item: item.x)
        ax.scatter([row.x for row in group], [row.recall for row in group], s=26, alpha=0.75, label=f"N={n_value}")
        xs = np.linspace(0.0, max([row.x for row in group] or [1.0]) * 1.05, 300)
        lam_n = max(1e-12, lambda0 + lambda1 * math.log1p(int(n_value)))
        ax.plot(xs, hill_curve(xs, lam_n, h), linewidth=1.6)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("x = ef_search * rho / k")
    ax.set_ylabel("Recall")
    ax.set_title("Per-N Hill recall fits")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8)
    path = output_dir / f"{tag}_hill_by_n.png"
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    paths.append(str(path))

    if per_n:
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        ns = np.asarray([row.table_vectors for row in per_n], dtype=np.float64)
        lambdas = np.asarray([row.lambda_fixed for row in per_n], dtype=np.float64)
        ax.scatter(np.log1p(ns), lambdas, s=36, label="fitted lambda_N")
        xs = np.linspace(float(np.min(np.log1p(ns))), float(np.max(np.log1p(ns))), 200)
        ax.plot(xs, lambda0 + lambda1 * xs, color="black", label="lambda0 + lambda1 log(1+N)")
        ax.set_xlabel("log(1+N)")
        ax.set_ylabel("lambda_N")
        ax.set_title("Second-stage lambda(N) fit")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8)
        path = output_dir / f"{tag}_lambda_of_n.png"
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
        paths.append(str(path))
    return paths


def _write_report(path: Path, rows: Sequence[RecallSample], per_n: Sequence[PerNFit], summary: dict[str, object], plots: Sequence[str]) -> None:
    lines = [
        "# ef_search Recall Fit",
        "",
        "Model:",
        "",
        "`Recall = x^h / (lambda(N)^h + x^h)`, where `x = ef_search * rho / k` and `lambda(N)=lambda0+lambda1*log1p(N)`.",
        "",
        "## Final Parameters",
        "",
        f"- h: {float(summary['h']):.8g}",
        f"- lambda0: {float(summary['lambda0']):.8g}",
        f"- lambda1: {float(summary['lambda1']):.8g}",
        f"- target_recall: {float(summary['target_recall']):.4f}",
        f"- global R2: {summary['global_recall_fit']['r2']}",
        f"- global RMSE: {summary['global_recall_fit']['rmse']:.6f}",
        "",
        "## Per-N Fit Quality",
        "",
        "| N | h_free | lambda_free | R2_free | RMSE_free | lambda_fixed | R2_fixed | RMSE_fixed |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in per_n:
        r2_free = "" if row.r2_free is None else f"{row.r2_free:.6f}"
        r2_fixed = "" if row.r2_fixed is None else f"{row.r2_fixed:.6f}"
        lines.append(
            f"| {row.table_vectors} | {row.h_free:.6g} | {row.lambda_free:.6g} | {r2_free} | {row.rmse_free:.6f} | {row.lambda_fixed:.6g} | {r2_fixed} | {row.rmse_fixed:.6f} |"
        )
    lines.extend(["", "## Required ef_search Examples", "", "| N | rho | required ef_search |", "|---:|---:|---:|"])
    topk = rows[0].topk if rows else 10
    target = float(summary["target_recall"])
    for n_value in sorted({int(row.table_vectors) for row in rows}):
        for rho in sorted({float(row.rho) for row in rows if int(row.table_vectors) == n_value}, reverse=True):
            ef = required_efs(n_value, rho, topk, target, float(summary["lambda0"]), float(summary["lambda1"]), float(summary["h"]))
            lines.append(f"| {n_value} | {rho:g} | {ef:.2f} |")
    lines.extend(["", "## Artifacts", ""])
    for plot in plots:
        lines.append(f"- `{plot}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fit ef_search needed for filtered HNSW recall using a two-stage Hill model.")
    parser.add_argument("--source-table", default="documentblocks")
    parser.add_argument("--n-values", default="10000,50000,100000")
    parser.add_argument("--rho-values", default="1.0,0.5,0.2,0.1,0.05,0.02")
    parser.add_argument("--efs-values", default="10,20,40,80,160,320,640,1000")
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--target-recall", type=float, default=0.99)
    parser.add_argument("--query-limit", type=int, default=20)
    parser.add_argument("--query-offset", type=int, default=0)
    parser.add_argument("--table-prefix", default="kmeans_train_efs_recall")
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--hnsw-m", type=int, default=16)
    parser.add_argument("--hnsw-ef-construction", type=int, default=64)
    parser.add_argument("--output-dir", type=Path, default=RESULT_DIR)
    parser.add_argument("--tag", default="efs_recall")
    parser.add_argument("--reuse-raw", type=Path, default=None, help="Fit from an existing raw CSV instead of probing PostgreSQL.")
    return parser


def _read_raw_csv(path: Path) -> list[RecallSample]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = []
        for raw in reader:
            rows.append(
                RecallSample(
                    table_name=str(raw.get("table_name", "")),
                    table_vectors=int(raw["table_vectors"]),
                    rho=float(raw.get("rho", raw.get("filter_selectivity", 1.0))),
                    filter_threshold=int(raw.get("filter_threshold", 0)),
                    topk=int(raw["topk"]),
                    ef_search=int(raw["ef_search"]),
                    x=float(raw.get("x", raw.get("normalized_effort", 0.0))),
                    recall=float(raw["recall"]),
                    query_count=int(raw.get("query_count", 0)),
                    avg_hnsw_ms=float(raw.get("avg_hnsw_ms", raw.get("avg_hnsw_time_ms", 0.0))),
                    avg_exact_ms=float(raw.get("avg_exact_ms", raw.get("avg_exact_time_ms", 0.0))),
                    avg_returned_rows=float(raw.get("avg_returned_rows", 0.0)),
                    plan_kind=str(raw.get("plan_kind", "unknown")),
                    use_in_fit=str(raw.get("use_in_fit", "true")).strip().lower() not in {"0", "false", "no"},
                )
            )
        return rows


def main() -> None:
    args = build_arg_parser().parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tag = str(args.tag)

    if args.reuse_raw is not None:
        rows = _read_raw_csv(Path(args.reuse_raw))
    else:
        rows = collect_recall_samples(
            source_table=str(args.source_table),
            n_values=parse_int_list(args.n_values),
            rho_values=parse_float_list(args.rho_values),
            ef_values=parse_int_list(args.efs_values),
            topk=int(args.topk),
            query_limit=int(args.query_limit),
            query_offset=int(args.query_offset),
            table_prefix=str(args.table_prefix),
            rebuild=bool(args.rebuild),
            hnsw_m=int(args.hnsw_m),
            hnsw_ef_construction=int(args.hnsw_ef_construction),
        )

    raw_csv = output_dir / f"{tag}_raw.csv"
    per_n_csv = output_dir / f"{tag}_per_n_fit.csv"
    summary_json = output_dir / f"{tag}_model.json"
    report_md = output_dir / f"{tag}_report.md"

    per_n, summary = fit_efs_model(rows, target_recall=float(args.target_recall))
    plots = _plot(output_dir, tag, rows, per_n, summary)

    _write_csv(raw_csv, rows, [field.name for field in RecallSample.__dataclass_fields__.values()])
    _write_csv(per_n_csv, per_n, [field.name for field in PerNFit.__dataclass_fields__.values()])
    _write_json(summary_json, {**summary, "raw_csv": str(raw_csv), "per_n_csv": str(per_n_csv), "plots": plots})
    _write_report(report_md, rows, per_n, summary, plots)

    print("[efs-fit] final model")
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"[efs-fit] report: {report_md}")


if __name__ == "__main__":
    main()

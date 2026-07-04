from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.append(project_root)

from basic_benchmark import efconfig
from basic_benchmark.common_function import (
    clear_faiss_cache,
    clear_ground_truth_cache,
    prepare_query_dataset,
    run_search_experiment,
)
from basic_benchmark.test_kmeans_partition import _ensure_index_state
from controller.kmeans import (
    apply_kmeans_update_batch,
    drop_indexes_for_materialized_partitions,
    kmeans_partition_search,
    load_current_partitions,
)


RESULT_DIR = Path(project_root) / "basic_benchmark" / "result"


def _str_to_bool(value: str) -> bool:
    lowered = str(value).lower()
    if lowered in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if lowered in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def _load_updates(path: str | os.PathLike[str]) -> list[dict]:
    with open(path, "r", encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, list):
        raise ValueError("update workload must be a JSON list")
    return [dict(item) for item in payload]


def run(args: argparse.Namespace) -> dict[str, object]:
    updates = _load_updates(args.update_workload)
    required = int(args.batch_size) * int(args.batches)
    if len(updates) < required:
        raise RuntimeError(f"Need {required} updates, but {args.update_workload} has {len(updates)}")

    partitions = load_current_partitions(refresh=True)
    if not partitions:
        raise RuntimeError("No kmeans partitions found. Run test_kmeans_partition.py --prepare true first.")
    if bool(args.enable_index):
        _ensure_index_state(partitions, str(args.index_type))
    else:
        drop_indexes_for_materialized_partitions()

    efconfig.kmeans_index_type = str(args.index_type)
    efconfig.ef_search = int(args.ef_search)
    efconfig.kmeans_ef_search = int(args.ef_search)

    queries = prepare_query_dataset(
        regenerate=False,
        num_queries=int(args.query_num),
        query_dataset_path=args.query_dataset_path,
    )[: int(args.query_num)]

    batch_results: list[dict[str, object]] = []
    for batch_index in range(int(args.batches)):
        start = batch_index * int(args.batch_size)
        end = start + int(args.batch_size)
        batch = updates[start:end]

        clear_ground_truth_cache()
        clear_faiss_cache()
        update_started = time.perf_counter()
        update_result = apply_kmeans_update_batch(
            batch,
            tau_del=float(args.tau_del),
            max_operations=int(args.max_operations),
            enable_maintenance=bool(args.enable_maintenance),
            create_indexes=bool(args.enable_index),
            index_type=str(args.index_type),
        )
        update_wall = time.perf_counter() - update_started

        clear_ground_truth_cache()
        clear_faiss_cache()
        query_result = run_search_experiment(
            queries=queries,
            search_func=kmeans_partition_search,
            queries_num=int(args.query_num),
            statistics_type=str(args.statistics_type),
            generator_type=f"{args.result_tag}_batch{batch_index + 1}",
            enable_index=bool(args.enable_index),
            iterations=int(args.iterations),
            index_type=str(args.index_type),
            record_recall=True,
            warm_up=bool(args.warm_up),
            use_ground_truth_cache=False,
        )
        avg_query_time = float(query_result.get("avg_query_time", 0.0) or 0.0)
        maintenance_timing_seconds = {
            str(key): float(value)
            for key, value in update_result.metadata.items()
            if str(key).endswith("_seconds")
            and str(key)
            not in {
                "update_apply_seconds",
                "maintenance_seconds",
                "total_update_batch_seconds",
            }
        }
        batch_summary = {
            "batch_index": int(batch_index + 1),
            "batch_size": int(len(batch)),
            "batch_id": int(update_result.batch_id),
            "applied_count": int(update_result.applied_count),
            "affected_partition_ids": list(update_result.affected_partition_ids),
            "rewritten_partition_ids": list(update_result.rewritten_partition_ids),
            "accepted_operations": [
                {
                    "op_type": candidate.op_type,
                    "partition_ids": list(candidate.partition_ids),
                    "delta_memory": int(candidate.delta_memory),
                    "delta_latency": float(candidate.delta_latency),
                }
                for candidate in update_result.accepted_operations
            ],
            "update_apply_seconds": float(update_result.metadata.get("update_apply_seconds", 0.0)),
            "maintenance_seconds": float(update_result.metadata.get("maintenance_seconds", 0.0)),
            "total_update_batch_seconds": float(update_result.metadata.get("total_update_batch_seconds", update_wall)),
            "measured_update_wall_seconds": float(update_wall),
            "maintenance_timing_seconds": maintenance_timing_seconds,
            "memory_budget": int(update_result.metadata.get("memory_budget", 0) or 0),
            "memory_before_selection": int(update_result.metadata.get("memory_before_selection", 0) or 0),
            "selection_mode": str(update_result.metadata.get("selection_mode", "")),
            "candidate_count": int(update_result.metadata.get("candidate_count", 0) or 0),
            "maintenance_metadata": {
                str(key): value
                for key, value in update_result.metadata.items()
                if isinstance(value, (str, int, float, bool)) or value is None
            },
            "affected_direct_partition_count": int(update_result.metadata.get("affected_direct_partition_count", 0) or 0),
            "affected_partition_count": int(update_result.metadata.get("affected_partition_count", 0) or 0),
            "route_repair_tenant_count": int(update_result.metadata.get("route_repair_tenant_count", 0) or 0),
            "route_repair_fallback_tenant_count": int(update_result.metadata.get("route_repair_fallback_tenant_count", 0) or 0),
            "avg_recall": float(query_result.get("avg_recall", 0.0) or 0.0),
            "avg_query_time_seconds": float(avg_query_time),
            "avg_qps_from_avg_time": float(1.0 / avg_query_time) if avg_query_time > 0 else 0.0,
        }
        batch_results.append(batch_summary)
        print(
            f"[kmeans-update] batch {batch_index + 1}: "
            f"update={batch_summary['update_apply_seconds']:.4f}s, "
            f"maintenance={batch_summary['maintenance_seconds']:.4f}s, "
            f"recall={batch_summary['avg_recall']:.4f}, "
            f"qps={batch_summary['avg_qps_from_avg_time']:.4f}",
            flush=True,
        )

    summary = {
        "experiment": "kmeans_update_batches",
        "batch_size": int(args.batch_size),
        "batches": int(args.batches),
        "query_num": int(args.query_num),
        "iterations": int(args.iterations),
        "statistics_type": str(args.statistics_type),
        "index_type": str(args.index_type),
        "ef_search": int(args.ef_search),
        "enable_maintenance": bool(args.enable_maintenance),
        "ground_truth_cache_used": False,
        "update_workload": str(args.update_workload),
        "query_dataset_path": str(args.query_dataset_path),
        "batches_result": batch_results,
    }
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = RESULT_DIR / f"kmeans_update_batches_{args.result_tag}.json"
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    print(f"[kmeans-update] summary saved to {output_path}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run kmeans noshared batched update experiment.")
    parser.add_argument("--update-workload", required=True)
    parser.add_argument("--query-dataset-path", default=str(Path(project_root) / "basic_benchmark" / "query_dataset.json"))
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--batches", type=int, default=3)
    parser.add_argument("--query-num", type=int, default=200)
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--statistics-type", choices=["sql", "system"], default="sql")
    parser.add_argument("--index-type", choices=["squidhnsw", "hnsw", "ivfflat"], default="squidhnsw")
    parser.add_argument("--ef-search", type=int, default=25)
    parser.add_argument("--enable-index", type=_str_to_bool, default=True)
    parser.add_argument("--warm-up", type=_str_to_bool, default=True)
    parser.add_argument("--tau-del", type=float, default=0.2)
    parser.add_argument("--max-operations", type=int, default=8)
    parser.add_argument("--enable-maintenance", type=_str_to_bool, default=True)
    parser.add_argument("--result-tag", default="kmeans_noshared_bs200_q200")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()

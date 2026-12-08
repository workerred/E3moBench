#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import copy
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))

from config import Config
from services.reference_prior_service import ReferencePriorService

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent.parent
EXPORTS_DIR = Config.EXPORTS_DIR


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_dimension_rows(exports_dir):
    rows_by_dimension = {}
    for dimension in ["valence", "arousal", "dominance"]:
        data = load_json(Path(exports_dir) / "dimensions" / f"{dimension}.json")
        rows_by_dimension[dimension] = data.get("items", [])
    return rows_by_dimension


def load_base_items():
    return {
        "evoked": ReferencePriorService.load_metadata_records("evoked"),
        "expressed": ReferencePriorService.load_metadata_records("expressed"),
    }


def build_base_map(items):
    return {str(item.get("video") or item.get("sample_video_name")): item for item in items}


def build_pair2score_documents(base_items, dimension_rows):
    docs = {}

    for pool_type, items in base_items.items():
        pool_items = []
        for item in items:
            merged = copy.deepcopy(item)
            merged["pair2score_vad"] = {}
            merged["final_VAD"] = {}
            video_key = str(item.get("video") or item.get("sample_video_name"))
            for dimension, rows in dimension_rows.items():
                match = next((row for row in rows if row.get("pool_type") == pool_type and row.get("video_filename") == video_key), None)
                if match is None or match.get("score_mu") is None:
                    raise ValueError(f"Missing offline estimate for {pool_type}/{video_key}/{dimension}; run BPA before exporting final VAD")
                merged["pair2score_vad"][dimension] = {
                    "mu": match.get("score_mu"),
                    "mode": match.get("score_mode"),
                    "sigma": match.get("score_sigma"),
                    "prior_mu": match.get("score_prior_mu"),
                    "delta_mu": round(float(match.get("score_mu", 0.0)) - float(match.get("score_prior_mu", 0.0)), 6),
                    "comparison_count": match.get("comparison_count"),
                    "unique_opponent_count": match.get("unique_opponent_count"),
                    "is_golden": match.get("is_golden"),
                    "golden_score": match.get("golden_score"),
                    "is_budget_ready": match.get("is_budget_ready"),
                    "is_full_ready": match.get("is_full_ready"),
                    "is_stalled": match.get("is_stalled"),
                    "is_converged": match.get("is_converged"),
                    "ingest_batch_id": match.get("ingest_batch_id"),
                }
                merged["final_VAD"][dimension] = match.get("score_mu")
                
            pool_items.append(merged)

        pool_items.sort(key=lambda x: int(x.get("sample_id", 10**9)))
        docs[pool_type] = {
            "pool_type": pool_type,
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "total_items": len(pool_items),
            "items": pool_items,
        }
    return docs


def build_summary_document(docs):
    summary = {}
    for pool_type, doc in docs.items():
        for dimension in ["valence", "arousal", "dominance"]:
            values = []
            non_golden_deltas = []
            non_golden_abs_deltas = []
            max_abs_delta = None
            max_item = None
            sigma_values = []
            item_count = 0
            non_golden_count = 0
            for item in doc.get("items", []):
                dim = item.get("pair2score_vad", {}).get(dimension)
                if not dim:
                    continue
                item_count += 1
                mu = float(dim.get("mu", 0.0))
                sigma = float(dim.get("sigma", 0.0))
                delta = float(dim.get("delta_mu", 0.0))
                values.append(mu)
                sigma_values.append(sigma)
                if max_abs_delta is None or abs(delta) > max_abs_delta:
                    max_abs_delta = abs(delta)
                    max_item = item.get("video") or item.get("sample_video_name")
                if not dim.get("is_golden"):
                    non_golden_count += 1
                    non_golden_deltas.append(delta)
                    non_golden_abs_deltas.append(abs(delta))

            key = f"{pool_type}_{dimension}"
            summary[key] = {
                "item_count": item_count,
                "non_golden_count": non_golden_count,
                "max_abs_delta_mu": round(max_abs_delta or 0.0, 6),
                "max_abs_delta_mu_item": max_item,
                "mean_delta_mu_non_golden": round(statistics.mean(non_golden_deltas), 6) if non_golden_deltas else 0.0,
                "mean_abs_delta_mu_non_golden": round(statistics.mean(non_golden_abs_deltas), 6) if non_golden_abs_deltas else 0.0,
                "mu_mean": round(statistics.mean(values), 6) if values else 0.0,
                "sigma_mean": round(statistics.mean(sigma_values), 6) if sigma_values else 0.0,
            }
    return summary


def save_documents(docs, summary, exports_dir):
    exports_dir = Path(exports_dir)
    (exports_dir).mkdir(parents=True, exist_ok=True)
    evoked_path = exports_dir / "evoked_hierarchical_soft_pair2score.json"
    expressed_path = exports_dir / "expressed_hierarchical_soft_pair2score.json"
    evoked_path_2 = exports_dir / "evoked_hierarchical_soft_final.json"
    expressed_path_2 = exports_dir / "expressed_hierarchical_soft_final.json"
    summary_path = exports_dir / "pair2score_vad_summary.json"
    evoked_path.write_text(json.dumps(docs["evoked"], ensure_ascii=False, indent=2), encoding="utf-8")
    expressed_path.write_text(json.dumps(docs["expressed"], ensure_ascii=False, indent=2), encoding="utf-8")
    evoked_path_2.write_text(json.dumps(docs["evoked"]["items"], ensure_ascii=False, indent=2), encoding="utf-8")
    expressed_path_2.write_text(json.dumps(docs["expressed"]["items"], ensure_ascii=False, indent=2), encoding="utf-8")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return evoked_path, expressed_path, summary_path


def plot_violin(docs, pool_type, out_path):
    labels = []
    data = []
    for dimension in ["valence", "arousal", "dominance"]:
        vals = []
        for item in docs[pool_type]["items"]:
            dim = item.get("pair2score_vad", {}).get(dimension)
            if dim and dim.get("mu") is not None:
                vals.append(float(dim["mu"]))
        labels.append(dimension.capitalize())
        data.append(vals)

    plt.figure(figsize=(8, 5))
    plt.violinplot(data, showmeans=True, showmedians=False)
    plt.xticks(range(1, len(labels) + 1), labels)
    plt.ylabel("Final Mu")
    plt.title(f"{pool_type.capitalize()} score distribution by dimension")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def parse_args():
    parser = argparse.ArgumentParser(description="Build pair2score VAD exports and violin plots")
    parser.add_argument("--exports-dir", default=str(EXPORTS_DIR), help="Base exports directory")
    return parser.parse_args()


def main():
    args = parse_args()
    exports_dir = Path(args.exports_dir)
    dimension_rows = load_dimension_rows(exports_dir)
    base_items = load_base_items()
    docs = build_pair2score_documents(base_items, dimension_rows)
    for pool,doc in docs.items():
        doc["scoring_runs"] = {}
        for dim in Config.DIMENSIONS:
            payload = load_json(exports_dir / "dimensions" / f"{dim}.json")
            doc["scoring_runs"][dim] = payload.get("run_metadata",{}).get(f"{pool}_{dim}")
    summary = build_summary_document(docs)
    evoked_path, expressed_path, summary_path = save_documents(docs, summary, exports_dir)
    evoked_plot = exports_dir / "evoked_score_violin.png"
    expressed_plot = exports_dir / "expressed_score_violin.png"
    plot_violin(docs, "evoked", evoked_plot)
    plot_violin(docs, "expressed", expressed_plot)
    print(f"saved: {evoked_path}")
    print(f"saved: {expressed_path}")
    print(f"saved: {summary_path}")
    print(f"saved: {evoked_plot}")
    print(f"saved: {expressed_plot}")


if __name__ == "__main__":
    main()

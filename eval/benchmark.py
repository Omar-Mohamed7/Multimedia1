"""
benchmark.py
────────────
Evaluation suite for the ColPali Multi-Modal RAG system.

Metrics:
  • Recall@K  – did the correct page appear in top-K? (when ground truth known)
  • MRR       – mean reciprocal rank
  • Latency   – end-to-end query time
  • Faithfulness – LLM-judged answer vs. retrieved content (when API available)
  • Modality coverage – retrieval score split by query modality type

Usage:
    python eval/benchmark.py --index_name esa_who
    python eval/benchmark.py --index_name esa_who --no_generation  # retrieval only
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from retrieval.retriever import ColPaliRetriever
from generation.vlm_answerer import VLMAnswerer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def run_benchmark(
    index_name: str,
    queries_path: Path,
    top_k: int = config.TOP_K,
    modes: list[str] = ("colpali", "hybrid"),
    run_generation: bool = True,
    output_dir: Path = Path("eval/results"),
):
    """Run the full evaluation suite and save results."""
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(queries_path) as f:
        queries = json.load(f)
    logger.info(f"Loaded {len(queries)} benchmark queries")

    retriever = ColPaliRetriever(index_name=index_name)
    answerer  = VLMAnswerer() if run_generation else None

    all_results = []

    for mode in modes:
        logger.info(f"\n═══ Retrieval mode: {mode} ═══")

        mode_results = []
        latencies    = []

        for q in tqdm(queries, desc=mode):
            t0 = time.time()
            results = retriever.search(q["question"], top_k=top_k, mode=mode)
            retrieval_latency = time.time() - t0

            answer_text = ""
            gen_latency = 0.0

            if run_generation and answerer and results:
                t1 = time.time()
                try:
                    ans = answerer.answer(q["question"], results, max_pages=3)
                    answer_text = ans.text
                except Exception as e:
                    logger.warning(f"Generation failed for {q['id']}: {e}")
                    answer_text = f"[Generation error: {e}]"
                gen_latency = time.time() - t1

            total_latency = retrieval_latency + gen_latency
            latencies.append(total_latency)

            row = {
                "query_id":          q["id"],
                "question":          q["question"],
                "modality":          q.get("modality", "unknown"),
                "mode":              mode,
                "top1_doc":          results[0].doc_name if results else "",
                "top1_page":         results[0].page_num if results else -1,
                "top1_score":        results[0].hybrid_score if results else 0.0,
                "top_k_docs":        [r.doc_name for r in results],
                "top_k_pages":       [r.page_num for r in results],
                "retrieval_latency": round(retrieval_latency, 3),
                "gen_latency":       round(gen_latency, 3),
                "total_latency":     round(total_latency, 3),
                "answer":            answer_text[:500] if answer_text else "",
            }

            # If ground truth is known, compute Recall and MRR
            gt_doc  = q.get("expected_doc")
            gt_page = q.get("expected_page")
            if gt_doc and gt_page:
                found_at = None
                for rank, r in enumerate(results, 1):
                    if r.doc_name == gt_doc and r.page_num == gt_page:
                        found_at = rank
                        break
                row["recall_at_1"] = int(found_at == 1) if found_at else 0
                row["recall_at_3"] = int(found_at <= 3) if found_at else 0
                row["recall_at_5"] = int(found_at <= 5) if found_at else 0
                row["rr"]          = 1.0 / found_at if found_at else 0.0
            else:
                row["recall_at_1"] = None
                row["recall_at_3"] = None
                row["recall_at_5"] = None
                row["rr"]          = None

            mode_results.append(row)
            all_results.append(row)

        # Print mode summary
        df = pd.DataFrame(mode_results)
        print(f"\n── {mode.upper()} Summary ──")
        print(f"  Queries run:      {len(df)}")
        print(f"  Avg latency:      {df['total_latency'].mean():.2f}s")
        print(f"  P95 latency:      {df['total_latency'].quantile(0.95):.2f}s")

        # Modality breakdown
        if "modality" in df.columns:
            print("\n  Avg retrieval score by modality:")
            for mod, grp in df.groupby("modality"):
                print(f"    {mod:10s}: {grp['top1_score'].mean():.4f}")

        if df["rr"].notna().any():
            valid = df[df["rr"].notna()]
            print(f"\n  MRR:              {valid['rr'].mean():.4f}")
            print(f"  Recall@1:         {valid['recall_at_1'].mean():.4f}")
            print(f"  Recall@3:         {valid['recall_at_3'].mean():.4f}")
            print(f"  Recall@5:         {valid['recall_at_5'].mean():.4f}")

    # Save all results
    df_all = pd.DataFrame(all_results)
    out_csv = output_dir / f"{index_name}_benchmark.csv"
    df_all.to_csv(out_csv, index=False)
    logger.info(f"\nResults saved to {out_csv}")

    # Print cross-mode comparison
    print("\n═══ Mode Comparison ═══")
    cmp = df_all.groupby("mode").agg(
        avg_score=("top1_score", "mean"),
        avg_latency=("total_latency", "mean"),
        n_queries=("query_id", "count"),
    ).round(4)
    print(cmp.to_string())

    # Save summary JSON
    summary = {
        "index_name":  index_name,
        "n_queries":   len(queries),
        "modes_tested": list(modes),
        "top_k":       top_k,
        "per_mode": {}
    }
    for mode in modes:
        sub = df_all[df_all["mode"] == mode]
        summary["per_mode"][mode] = {
            "avg_retrieval_score": round(float(sub["top1_score"].mean()), 4),
            "avg_total_latency_s": round(float(sub["total_latency"].mean()), 3),
        }
        if sub["rr"].notna().any():
            valid = sub[sub["rr"].notna()]
            summary["per_mode"][mode]["mrr"]        = round(float(valid["rr"].mean()), 4)
            summary["per_mode"][mode]["recall_at_1"] = round(float(valid["recall_at_1"].mean()), 4)
            summary["per_mode"][mode]["recall_at_5"] = round(float(valid["recall_at_5"].mean()), 4)

    out_json = output_dir / f"{index_name}_summary.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Summary saved to {out_json}")

    return df_all


# ── CLI ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run ColPali RAG evaluation benchmark")
    parser.add_argument("--index_name",    type=str, required=True)
    parser.add_argument("--queries",       type=Path, default=Path("eval/queries.json"))
    parser.add_argument("--top_k",         type=int,  default=config.TOP_K)
    parser.add_argument("--modes",         nargs="+", default=["colpali", "hybrid"])
    parser.add_argument("--no_generation", action="store_true")
    parser.add_argument("--output_dir",    type=Path, default=Path("eval/results"))
    args = parser.parse_args()

    run_benchmark(
        index_name=args.index_name,
        queries_path=args.queries,
        top_k=args.top_k,
        modes=args.modes,
        run_generation=not args.no_generation,
        output_dir=args.output_dir,
    )

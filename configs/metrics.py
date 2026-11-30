
import math
from typing import List, Dict

def recall_at_k(ranked_items: List[str], ground_truth: List[str], k: int) -> float:
    if not ground_truth:
        return 0.0
    top_k = set(ranked_items[:k])
    hits = sum(1 for g in ground_truth if g in top_k)
    return hits / len(ground_truth)

def mrr(ranked_items: List[str], ground_truth: List[str]) -> float:
    gt_set = set(ground_truth)
    for idx, item in enumerate(ranked_items, start=1):
        if item in gt_set:
            return 1.0 / idx
    return 0.0

def ndcg_at_k(ranked_items: List[str], ground_truth: List[str], k: int) -> float:
    gt_set = set(ground_truth)
    dcg = 0.0
    for idx, item in enumerate(ranked_items[:k], start=1):
        if item in gt_set:
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(len(gt_set), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0

def evaluate_predictions(predictions: List[dict], instances_by_id: Dict[str, dict], ks=(1, 10, 50)) -> dict:
    results = {f"Recall@{k}": [] for k in ks}
    results["MRR"] = []
    results["NDCG@10"] = []
    for pred in predictions:
        inst = instances_by_id[pred["instance_id"]]
        gt = inst["ground_truth_items"]
        ranked = pred["ranked_items"]
        for k in ks:
            results[f"Recall@{k}"].append(recall_at_k(ranked, gt, k))
        results["MRR"].append(mrr(ranked, gt))
        results["NDCG@10"].append(ndcg_at_k(ranked, gt, 10))
    return {metric: sum(vals) / len(vals) if vals else 0.0 for metric, vals in results.items()}

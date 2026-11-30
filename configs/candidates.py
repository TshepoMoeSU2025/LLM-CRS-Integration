
import json

def _load_kbrd_predictions(base_path):
    predictions = {}
    with open(f"{base_path}/outputs/kbrd/kbrd_predictions.jsonl") as f:
        for line in f:
            pred = json.loads(line)
            predictions[pred["instance_id"]] = pred["ranked_items"]
    return predictions

def get_candidates(instance: dict, base_path: str, top_n: int = 50):
    """
    Real KBRD Top-50 candidate pool. Memory and RAG rerank THIS pool,
    per Chapter 3\'s shared-candidate design.
    """
    predictions = _load_kbrd_predictions(base_path)
    instance_id = instance["instance_id"]
    if instance_id in predictions:
        return predictions[instance_id][:top_n]
    else:
        print(f"WARNING: {instance_id} not found in KBRD predictions")
        return []

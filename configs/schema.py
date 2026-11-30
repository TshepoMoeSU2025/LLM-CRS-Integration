
from dataclasses import dataclass, field, asdict
from typing import List, Optional
import json

@dataclass
class EvalInstance:
    instance_id: str
    dialogue_id: str
    turn_id: int
    dialogue_history: str
    mentioned_movies: List[str] = field(default_factory=list)
    user_preferences: List[str] = field(default_factory=list)
    ground_truth_items: List[str] = field(default_factory=list)
    candidate_items: List[str] = field(default_factory=list)
    def to_dict(self): return asdict(self)

@dataclass
class Prediction:
    instance_id: str
    system: str
    action: str = "recommend"
    ranked_items: List[str] = field(default_factory=list)
    response: Optional[str] = None
    retrieved_memory: List[str] = field(default_factory=list)
    retrieved_evidence: List[str] = field(default_factory=list)
    latency_ms: Optional[float] = None
    peak_gpu_mb: Optional[float] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    def to_dict(self): return asdict(self)

def save_jsonl(records, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            d = r.to_dict() if hasattr(r, "to_dict") else r
            f.write(json.dumps(d) + "\n")

def load_jsonl(path):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records

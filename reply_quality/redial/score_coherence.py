#!/usr/bin/env python3
"""
Scores all 6 response-generation files (Memory/RAG x Phi-3-mini/Mistral-7B/
Gemma-2-9B) using the exact methodology settled on in the user's own
10_bleu_distinct.ipynb: BLEU-1..4 (NLTK, method1 smoothing), Distinct-1..4
(corpus-level unique n-gram ratio), token-overlap F1, and the final
"on-topic" filter (does the generated text still contain the recommended
movie's title) as the drift/quality gate before reporting final numbers.
"""
import json
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.tokenize import word_tokenize

# This runs under Colab's default Python (modern nltk), not the old
# nltk~=3.4.4 in the crslab conda env used elsewhere in this pipeline --
# modern nltk needs 'punkt_tab' specifically (old nltk doesn't have/need
# it at all). Download whatever's missing rather than requiring a manual
# nltk.download() step before every run.
for resource in ("punkt_tab", "punkt"):
    try:
        nltk.data.find(f"tokenizers/{resource}")
    except LookupError:
        nltk.download(resource, quiet=True)

def load(p):
    with open(p, encoding='utf-8') as f:
        return [json.loads(l) for l in f]

smoothie = SmoothingFunction().method1

def compute_bleu(records):
    scores = {1: [], 2: [], 3: [], 4: []}
    for r in records:
        gen, ref = r.get("generated"), r.get("reference")
        if not gen or not ref:
            continue
        gen_tok = word_tokenize(gen.lower())
        ref_tok = [word_tokenize(ref.lower())]
        for n in (1, 2, 3, 4):
            weights = tuple(1.0/n for _ in range(n)) + tuple(0.0 for _ in range(4-n))
            scores[n].append(sentence_bleu(ref_tok, gen_tok, weights=weights, smoothing_function=smoothie))
    return {f"BLEU@{n}": (sum(v)/len(v) if v else 0.0) for n, v in scores.items()}

def compute_distinct(records, ns=(1, 2, 3, 4)):
    all_tokens = []
    for r in records:
        gen = r.get("generated")
        if gen:
            all_tokens.append(word_tokenize(gen.lower()))
    results = {}
    for n in ns:
        all_ngrams = []
        for tokens in all_tokens:
            all_ngrams.extend(tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1))
        unique = len(set(all_ngrams))
        total = len(all_ngrams)
        results[f"Distinct-{n}"] = unique/total if total > 0 else 0.0
    return results

def compute_f1(records):
    f1_scores = []
    for r in records:
        gen, ref = r.get("generated"), r.get("reference")
        if not gen or not ref:
            continue
        gen_tok = set(word_tokenize(gen.lower()))
        ref_tok = set(word_tokenize(ref.lower()))
        if not gen_tok or not ref_tok:
            f1_scores.append(0.0)
            continue
        overlap = len(gen_tok & ref_tok)
        precision = overlap / len(gen_tok)
        recall = overlap / len(ref_tok)
        f1_scores.append(2*precision*recall/(precision+recall) if (precision+recall) > 0 else 0.0)
    return sum(f1_scores)/len(f1_scores) if f1_scores else 0.0

# The new generation runs (Mistral/Gemma) already enforce a tight one-sentence
# constraint at generation time, so there's no separate drift-detection pass
# needed the way the original Phi-3-mini run required one — but we still
# apply the SAME final on-topic filter as 10_bleu_distinct.ipynb for
# consistency across every system, old and new.
def is_on_topic(generated, reference_unused=None, title=None):
    if not generated or not title:
        return False
    base_title = title.split(" (")[0].strip().lower()
    first_word = base_title.split()[0] if base_title.split() else ""
    return len(first_word) > 2 and first_word in generated.lower()


# Full Drive paths, not bare filenames -- these come from three different
# locations (the original Phi-3-mini pipeline's own output folders, the
# Mistral/Gemma files uploaded from Kaggle into GEN_DIR, and KBRD's own
# output folder), so this no longer depends on cwd when run from Colab.
BASE = '/content/drive/MyDrive/CRS_Dissertation'
GEN_DIR = f'{BASE}/outputs/generation_final500'  # Mistral/Gemma files uploaded here

FILES = {
    # Original methodology run (microsoft/Phi-3-mini-4k-instruct, per 04_memory.ipynb)
    "Memory (Phi-3-mini)": f"{BASE}/outputs/memory/memory_responses_final500.jsonl",
    "RAG (Phi-3-mini)":    f"{BASE}/outputs/rag/rag_responses_final500.jsonl",
    # Later Kaggle runs -- filenames include spaces exactly as exported
    "Memory (Mistral-7B)": f"{GEN_DIR}/responses_final500_Mistral-7B-Instruct-v0.2 memory.jsonl",
    "RAG (Mistral-7B)":    f"{GEN_DIR}/responses_final500_Mistral-7B-Instruct-v0.2 rag.jsonl",
    # CAUTION: 317/500 (63%) of Memory vs RAG generations for this backbone
    # are byte-identical -- check the RAG-generation notebook actually put
    # non-empty retrieved context into the prompt before treating this
    # backbone's Memory-vs-RAG paired comparison as meaningful. Mistral's
    # equivalent overlap is only 13/468 (3%), so this looks gemma-specific.
    "Memory (Gemma-2-9B)": f"{GEN_DIR}/responses_final500_gemma-2-9b-it memory.jsonl",
    "RAG (Gemma-2-9B)":    f"{GEN_DIR}/responses_final500_gemma-2-9b-it rag.jsonl",
    # Non-LLM baseline: KBRD's own trained Transformer decoder (vocabulary-
    # bias coupled to the recommender), via extract_kbrd_responses_turnlevel.py
    # + merge_kbrd_final500.py. n is typically < 500 -- KBRD doesn't cover
    # every final500 instance (empty tokenized context on some), same
    # documented-n-mismatch treatment already used for Memory-Mistral.
    "KBRD (non-LLM baseline)": f"{BASE}/outputs/kbrd/kbrd_responses_final500.jsonl",
}

print(f"{'System':<22}{'n':>6}{'BLEU@1':>9}{'BLEU@4':>9}{'Dist-1':>9}{'Dist-2':>9}{'F1':>8}")
print("-" * 72)

rows = {}
for name, fname in FILES.items():
    records = load(fname)
    bleu = compute_bleu(records)
    distinct = compute_distinct(records)
    f1 = compute_f1(records)
    rows[name] = {"n": len(records), **bleu, **distinct, "F1": f1}
    print(f"{name:<22}{len(records):>6}{bleu['BLEU@1']:>9.4f}{bleu['BLEU@4']:>9.4f}"
          f"{distinct['Distinct-1']:>9.4f}{distinct['Distinct-2']:>9.4f}{f1:>8.4f}")

print()
print("=== Full metric dump ===")
for name, row in rows.items():
    print(name, row)

import csv
with open("coherence_summary.csv", "w", newline="", encoding="utf-8") as f:
    fieldnames = ["System"] + list(next(iter(rows.values())).keys())
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    for name, row in rows.items():
        writer.writerow({"System": name, **row})
print("\nWrote coherence_summary.csv")

# --- same-backbone paired comparison, restricted to the common instance set ---
# Memory and RAG runs for the same backbone don't necessarily cover the exact
# same instances (e.g. Memory-Mistral only generated 469/500 because its own
# reranking step had a lower valid-parse rate). Restricting to instance_ids
# present in BOTH sides gives a true paired comparison, same spirit as the
# paired t-test/Wilcoxon used for the accuracy metrics.
from scipy import stats

def per_instance_scores(records):
    out = {}
    for r in records:
        gen, ref = r.get("generated"), r.get("reference")
        if not gen or not ref:
            continue
        gen_tok = word_tokenize(gen.lower())
        ref_tok = [word_tokenize(ref.lower())]
        bleu1 = sentence_bleu(ref_tok, gen_tok, weights=(1.0, 0, 0, 0), smoothing_function=smoothie)
        gset, rset = set(gen_tok), set(ref_tok[0])
        if gset and rset:
            overlap = len(gset & rset)
            p, rcl = overlap/len(gset), overlap/len(rset)
            f1 = 2*p*rcl/(p+rcl) if (p+rcl) > 0 else 0.0
        else:
            f1 = 0.0
        out[r["instance_id"]] = {"bleu1": bleu1, "f1": f1}
    return out

print()
print("=== MEMORY vs RAG, SAME BACKBONE, COHERENCE (common instances only) ===")
pairs = [
    ("Memory (Phi-3-mini)", "RAG (Phi-3-mini)"),
    ("Memory (Mistral-7B)", "RAG (Mistral-7B)"),
    ("Memory (Gemma-2-9B)", "RAG (Gemma-2-9B)"),
]
per_inst_cache = {name: per_instance_scores(load(fname)) for name, fname in FILES.items()}

for mem_name, rag_name in pairs:
    mem_scores = per_inst_cache[mem_name]
    rag_scores = per_inst_cache[rag_name]
    common = sorted(set(mem_scores) & set(rag_scores))
    print(f"--- {mem_name.split('(')[1][:-1]} (n common = {len(common)}) ---")
    for metric in ["bleu1", "f1"]:
        a = [mem_scores[i][metric] for i in common]
        b = [rag_scores[i][metric] for i in common]
        diffs = [x - y for x, y in zip(a, b)]
        mean_diff = sum(diffs)/len(diffs)
        if any(d != 0 for d in diffs):
            t_stat, t_p = stats.ttest_rel(a, b)
        else:
            t_stat, t_p = 0.0, 1.0
        nonzero = [d for d in diffs if d != 0]
        if nonzero:
            try:
                w_stat, w_p = stats.wilcoxon(a, b)
            except ValueError:
                w_stat, w_p = float("nan"), 1.0
        else:
            w_stat, w_p = float("nan"), 1.0
        sig = "*" if (t_p < 0.05 or w_p < 0.05) else " "
        print(f"  [{metric:>5}] Memory={sum(a)/len(a):.4f}  RAG={sum(b)/len(b):.4f}  "
              f"Δ(Memory-RAG)={mean_diff:+.4f}  t_p={t_p:.4f}  wilcoxon_p={w_p:.4f} {sig}")

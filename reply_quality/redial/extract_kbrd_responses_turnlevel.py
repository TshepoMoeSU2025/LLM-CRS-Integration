"""
extract_kbrd_responses_turnlevel.py

Runs KBRD's OWN trained conversational decoder (the Transformer decoder
coupled to the recommender's vocabulary bias — Chen et al. 2019) over the
frozen turn-level eval instances, to produce `generated` response text
comparable to the Memory/RAG LLM-generation outputs, so KBRD's coherence
(BLEU/Distinct/F1) can be scored with the SAME score_coherence.py used for
every other system.

This is the missing counterpart to extract_kbrd_candidates_turnlevel.py:
that script only ever called model.recommend() to get ranked_items; this
one calls model.converse() to get generated text, using the SAME
checkpoint-loading and context_entities-building logic for consistency,
but against outputs/kbrd/checkpoint_with_conv/KBRD_full.pth specifically
(the checkpoint trained WITH the conv/response-generation module, per
03_kbrd_conv.ipynb — the plain checkpoint/KBRD.pth may not have a
meaningfully-trained decoder).

Run this exactly like extract_kbrd_candidates_turnlevel.py: inside the
`crslab` conda env, after the model-build cells in a KBRD notebook
(mount drive, conda/CRSLab setup, copy checkpoint to /content/CRSLab/save/).

    source /content/miniconda/bin/activate crslab
    python extract_kbrd_responses_turnlevel.py
"""
import json
import re
import time
import torch
import sys

sys.path.insert(0, '/content/CRSLab')
from crslab.config import Config
from crslab.data import get_dataset
from crslab.model import get_model

BASE = '/content/drive/MyDrive/CRS_Dissertation'
CRSLAB = '/content/CRSLab'

# Checkpoint trained WITH the conv module (see 03_kbrd_conv.ipynb). The
# plain outputs/kbrd/checkpoint/KBRD.pth is NOT used here — use that one
# only if you specifically want to test an untrained/undertrained decoder.
CHECKPOINT_SRC = f'{BASE}/outputs/kbrd/checkpoint_with_conv/KBRD_full.pth'
CHECKPOINT_DST = f'{CRSLAB}/save/KBRD_full.pth'

# Max tokens to greedily decode per response. model.longest_label is a
# plain attribute, NOT part of the checkpoint's state_dict (it's set from
# opt.get('longest_label', 1) at __init__ and only mutated in-memory
# during training) -- so it MUST be set explicitly here, or decode_greedy
# will generate exactly 1 token per response.
MAX_GEN_LEN = 40

BATCH_SIZE = 32

pattern = re.compile(r"@(\d+)")

# --- Step 0: copy the CONV checkpoint into place (distinct from the
# plain recommendation-only checkpoint extract_kbrd_candidates used) ---
import shutil, os
os.makedirs(os.path.dirname(CHECKPOINT_DST), exist_ok=True)
shutil.copy(CHECKPOINT_SRC, CHECKPOINT_DST)
print(f"Copied {CHECKPOINT_SRC} -> {CHECKPOINT_DST}")

# --- Step 1: build Config + dataset (same as extract_kbrd_candidates_turnlevel.py) ---
config = Config(f'{CRSLAB}/config/crs/kbrd/redial.yaml', '0', False)
CRS_dataset = get_dataset(config, config['tokenize'], False, False)
vocab = CRS_dataset.vocab
side_data = CRS_dataset.side_data

entity2id = vocab['entity2id']
tok2ind = vocab['tok2ind']
ind2tok = vocab['ind2tok']
pad_token_idx = vocab['pad']
start_token_idx = vocab['start']
end_token_idx = vocab['end']
unk_token_idx = vocab['unk']
item_ids = side_data['item_entity_ids']

context_truncate = config.get('context_truncate', 1024)

device = torch.device('cuda:0')

# --- Step 2: build model, load the CONV checkpoint, set longest_label ---
model = get_model(config, config['model'], device, vocab, side_data).to(device)
ckpt = torch.load(CHECKPOINT_DST, map_location=device)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()
model.longest_label = MAX_GEN_LEN
print(f"Model loaded from {CHECKPOINT_DST}; longest_label set to {MAX_GEN_LEN}.")

# --- Step 3: rebuild movieId <-> DBpedia URI mapping (same as before) ---
def build_movieid_to_entity_map(paths):
    mapping = {}
    for path in paths:
        data = json.load(open(path))
        for conv in data:
            for utt in conv['dialog']:
                text = utt['text']
                movies = utt.get('movies', [])
                ids_in_text = [tok[1:] for tok in text if tok.startswith('@')]
                if len(ids_in_text) == len(movies) and len(movies) > 0:
                    for rid, uri in zip(ids_in_text, movies):
                        mapping[rid] = uri
    return mapping

nltk_dir = f'{CRSLAB}/data/dataset/redial/nltk'
movieid_to_entity = build_movieid_to_entity_map([
    f'{nltk_dir}/train_data.json',
    f'{nltk_dir}/valid_data.json',
    f'{nltk_dir}/test_data.json',
])
print(f"movieId<->entity mapping: {len(movieid_to_entity)} entries")

# --- Step 4: load the FROZEN turn-level instances (single source of truth) ---
frozen_path = f'{BASE}/data/processed/redial/eval_instances_turnlevel_FROZEN_v1.jsonl'
instances = []
with open(frozen_path) as f:
    for line in f:
        instances.append(json.loads(line))
print(f"Loaded {len(instances)} frozen turn-level instances")

# Best-effort lookup of the ground-truth reference response field. The
# Memory/RAG response jsonls carry a `reference` field; the frozen
# instance file itself may use a different key. Try the common
# candidates and fail loudly (listing available keys) rather than
# silently mis-mapping the wrong field.
REFERENCE_KEY_CANDIDATES = ["reference", "target_response", "response", "gold_response", "ground_truth_response"]
reference_key = None
for k in REFERENCE_KEY_CANDIDATES:
    if k in instances[0]:
        reference_key = k
        break
if reference_key is None:
    print(f"WARNING: none of {REFERENCE_KEY_CANDIDATES} found in frozen instance.")
    print(f"Available keys on first instance: {sorted(instances[0].keys())}")
    print("Proceeding with reference=None for all instances -- BLEU/F1 will be unscoreable "
          "until this is fixed (Distinct-n can still be computed on `generated` alone).")
else:
    print(f"Using '{reference_key}' as the ground-truth reference field.")


def build_context_entities_from_history(dialogue_history: str):
    """Same approach as extract_kbrd_candidates_turnlevel.py: builds
    context directly from @movieId mentions in the audited dialogue_history
    string, for exact alignment with the leakage-audited history."""
    seen = set()
    context = []
    for movie_id in pattern.findall(dialogue_history):
        uri = movieid_to_entity.get(movie_id)
        if uri is None:
            continue
        eid = entity2id.get(uri)
        if eid is not None and eid not in seen:
            seen.add(eid)
            context.append(eid)
    return context


def tokenize_history(dialogue_history: str):
    """Tokenizes dialogue_history into KBRD's word-level vocab ids,
    keeping @movieId mentions as single atomic tokens -- matching the
    granularity CRSLab's own _merge_conv_data sees in the raw ReDial
    nltk-tokenized text (where "@123456" is already one token, not
    split by punctuation rules). Falls back to vocab['unk'] for any
    token not in tok2ind, exactly like training-time lookup did.
    """
    import nltk
    # NOTE: this project's requirements.txt pins nltk~=3.4.4, which predates
    # the 'punkt_tab' resource format entirely (introduced in much later
    # NLTK releases). Checking for 'punkt_tab' on this old version throws
    # OSError (not LookupError) from a bad internal path guess -- only
    # 'punkt' itself is needed/valid here.
    try:
        nltk.data.find('tokenizers/punkt')
    except (LookupError, OSError):
        nltk.download('punkt', quiet=True)

    # Protect "@digits" spans as atomic tokens before nltk tokenizes the rest.
    spans = list(pattern.finditer(dialogue_history))
    tokens = []
    cursor = 0
    for m in spans:
        if m.start() > cursor:
            tokens.extend(nltk.word_tokenize(dialogue_history[cursor:m.start()]))
        tokens.append(m.group(0))  # e.g. "@123456", kept whole
        cursor = m.end()
    if cursor < len(dialogue_history):
        tokens.extend(nltk.word_tokenize(dialogue_history[cursor:]))

    ids = [tok2ind.get(tok, unk_token_idx) for tok in tokens]
    # truncate_tail=False (keep the END of a too-long context), matching
    # conv_batchify's truncate(..., context_truncate, truncate_tail=False)
    if len(ids) > context_truncate:
        ids = ids[-context_truncate:]
    return ids


def ind2txt(inds, end_tok_idx):
    words = []
    for ind in inds:
        if isinstance(ind, torch.Tensor):
            ind = ind.item()
        if ind == end_tok_idx:
            break
        if ind in (pad_token_idx, start_token_idx):
            continue
        words.append(ind2tok.get(ind, 'unk'))
    return ' '.join(words)


def padded_tensor_left(items, pad_idx):
    """pad_tail=False equivalent: left-pad so real tokens sit at the end,
    matching conv_batchify's context_tokens construction exactly."""
    lens = [len(x) for x in items]
    t = max(max(lens), 1)
    out = torch.full((len(items), t), pad_idx, dtype=torch.long)
    for i, (item, length) in enumerate(zip(items, lens)):
        if length == 0:
            continue
        out[i, t - length:] = torch.tensor(item, dtype=torch.long)
    return out


# --- Step 5: run generation in batches ---
results = []
skipped_empty = 0

with torch.no_grad():
    for start in range(0, len(instances), BATCH_SIZE):
        chunk = instances[start:start + BATCH_SIZE]
        batch_context_tokens, batch_context_entities, batch_meta = [], [], []

        for inst in chunk:
            history = inst['dialogue_history']
            ctx_tokens = tokenize_history(history)
            if not ctx_tokens:
                skipped_empty += 1
                continue
            batch_context_tokens.append(ctx_tokens)
            batch_context_entities.append(build_context_entities_from_history(history))
            batch_meta.append(inst)

        if not batch_context_tokens:
            continue

        context_tokens_t = padded_tensor_left(batch_context_tokens, pad_token_idx).to(device)
        dummy_response = torch.zeros((len(batch_context_tokens), 1), dtype=torch.long).to(device)

        batch = {
            "context_tokens": context_tokens_t,
            "context_entities": batch_context_entities,
            "response": dummy_response,
        }

        t0 = time.time()
        preds = model.converse(batch, mode='test')  # (bsz, seqlen)
        elapsed_ms = (time.time() - t0) * 1000.0
        per_instance_ms = elapsed_ms / len(batch_context_tokens)

        for i, inst in enumerate(batch_meta):
            generated = ind2txt(preds[i].tolist(), end_token_idx)
            results.append({
                "instance_id": inst["instance_id"],
                "system": "kbrd",
                "action": "respond",
                "generated": generated,
                "reference": inst.get(reference_key) if reference_key else None,
                "latency_ms": per_instance_ms,
            })

        done = start + len(chunk)
        if done % 500 < BATCH_SIZE:
            print(f"Processed ~{done}/{len(instances)}...")
            print(f"  sample generated: {results[-1]['generated']!r}")

print(f"\nGenerated responses for {len(results)}/{len(instances)} instances")
print(f"Skipped (empty tokenized context): {skipped_empty}")

out_path = f'{BASE}/outputs/kbrd/kbrd_responses_turnlevel.jsonl'
with open(out_path, 'w') as f:
    for r in results:
        f.write(json.dumps(r) + '\n')
print(f"\nSaved {len(results)} generated responses to {out_path}")

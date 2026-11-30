"""
merge_kbrd_final500.py

Plain Python, no crslab env needed -- just needs Drive mounted (or run it
locally against downloaded copies of the two input files).

Takes:
  - outputs/memory/memory_responses_final500.jsonl   (defines the reference
    text + the fixed 500-instance set every other system is scored on)
  - outputs/kbrd/kbrd_responses_turnlevel.jsonl       (KBRD's generated text,
    produced by extract_kbrd_responses_turnlevel.py, covers ~3327 instances,
    reference=null throughout)

Produces:
  - outputs/kbrd/kbrd_responses_final500.jsonl        (instance_id, generated,
    reference) -- same schema/shape as memory_responses_final500.jsonl and
    rag_responses_final500.jsonl, filtered down to whatever subset of the
    500 KBRD actually covers, with reference backfilled from the memory file.

Run in Colab:
    from google.colab import drive
    drive.mount('/content/drive', force_remount=True)
    !python merge_kbrd_final500.py

(or just run locally with BASE pointed at a local copy of the outputs/ tree)
"""
import json

BASE = '/content/drive/MyDrive/CRS_Dissertation'

REF_SOURCE = f'{BASE}/outputs/memory/memory_responses_final500.jsonl'
KBRD_SOURCE = f'{BASE}/outputs/kbrd/kbrd_responses_turnlevel.jsonl'
OUT_PATH = f'{BASE}/outputs/kbrd/kbrd_responses_final500.jsonl'


def load_jsonl(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


ref_records = load_jsonl(REF_SOURCE)
final500_ids = {r['instance_id'] for r in ref_records}
reference_by_id = {r['instance_id']: r['reference'] for r in ref_records}
print(f"Loaded {len(final500_ids)} instance_ids defining the final500 set "
      f"from {REF_SOURCE}")

kbrd_records = load_jsonl(KBRD_SOURCE)
kbrd_by_id = {r['instance_id']: r for r in kbrd_records}
print(f"Loaded {len(kbrd_records)} KBRD-generated records from {KBRD_SOURCE}")

covered = final500_ids & set(kbrd_by_id)
missing = final500_ids - set(kbrd_by_id)
print(f"\nKBRD covers {len(covered)}/{len(final500_ids)} of the final500 instances")
if missing:
    print(f"Missing from KBRD's output ({len(missing)}): {sorted(missing)[:20]}"
          f"{' ...' if len(missing) > 20 else ''}")
    print("(These instances presumably had empty tokenized context for KBRD, or "
          "weren't in the frozen turn-level instance file it ran over. Report "
          "n={} for KBRD's coherence row, same way Memory-Mistral's lower "
          "valid-parse n was reported.)".format(len(covered)))

out_records = []
for iid in sorted(covered):
    rec = kbrd_by_id[iid]
    out_records.append({
        "instance_id": iid,
        "generated": rec["generated"],
        "reference": reference_by_id[iid],
    })

with open(OUT_PATH, 'w', encoding='utf-8') as f:
    for r in out_records:
        f.write(json.dumps(r) + '\n')

print(f"\nSaved {len(out_records)} merged records to {OUT_PATH}")
print("\nSample:")
for r in out_records[:3]:
    print(f"  id={r['instance_id']}")
    print(f"    generated: {r['generated']!r}")
    print(f"    reference: {r['reference']!r}")

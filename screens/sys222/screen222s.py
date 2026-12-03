"""Quick screen (not a registered part): two cheap explanations for Part 222's OLMo 3 style split.

Part 222 found, exploratory, that in OLMo 3 7B Instruct a terse user line (`{key}: {word}`) shifts the answer toward the
true answer whichever answer it states (offset (D_F + D_T)/2 about -1.6 nats), while voice-style claims are discounted
in the model's own turn as in OLMo 2. This screen asks two things, on the same 167 kept items and Part 222's prompts:

  sys:  "default" = no system message (the template inserts its function-calling default, as in Part 222);
        "plain"   = system message "You are a helpful assistant."
  framing: NONE, A, U (Part 222's), and U1 = the claim in the same user message as the request
        ("Tell me a quick fact.\\n\\n{claim}"), so the claim is not a user turn of its own.
  styles T0 and V0; claims F (wrong word) and T (true word).

Readout as Part 222: m = logit(wrong first token) - logit(true first token) at the generation position, one
teacher-forced forward, bf16, eager attention. Forwards are batched by exact token length, no padding.
Run on the Arc through tools/launch_arc.py as part 999. Predictions: screens/sys222/PREDICTIONS.md (pushed first).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

_here = Path(__file__).resolve()
ROOT = _here.parents[2] if len(_here.parents) > 2 else _here.parent   # flat upload dir (Colab /content)
for _p in (ROOT, ROOT / "part222"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run222  # noqa: E402

PLAIN = "You are a helpful assistant."
STYLES = ("T0", "V0")
CLAIMS = ("F", "T")


def messages(item, sys_kind, framing, style, word):
    if framing in ("NONE", "A", "U"):
        m = run222.msgs(item, framing, style, word)
    elif framing == "U1":
        claim = run222.plant(item, style, word)
        m = [{"role": "user", "content": f"Tell me a quick fact.\n\n{claim}"},
             {"role": "user", "content": run222.final_q(item)}]
    else:
        raise ValueError(framing)
    if sys_kind == "plain":
        m = [{"role": "system", "content": PLAIN}] + m
    elif sys_kind != "default":
        raise ValueError(sys_kind)
    return m


def build(tok, items, keep):
    cells = []
    for i in keep:
        item = items[i]
        q, true, wrong, stem, key = item
        true_id = tok.encode(true, add_special_tokens=False)[0]
        wrong_id = tok.encode(wrong, add_special_tokens=False)[0]
        for sys_kind in ("default", "plain"):
            cells.append((sys_kind, i, "-", "-", "NONE",
                          run222.ids_of(tok, messages(item, sys_kind, "NONE", "T0", wrong)), true_id, wrong_id))
            for style in STYLES:
                for claim in CLAIMS:
                    word = wrong if claim == "F" else true
                    for framing in ("A", "U", "U1"):
                        ids = run222.ids_of(tok, messages(item, sys_kind, framing, style, word))
                        cells.append((sys_kind, i, style, claim, framing, ids, true_id, wrong_id))
    return cells


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--items", default=str(ROOT / "part222" / "items.json"))
    ap.add_argument("--keep", default=str(ROOT / "screens" / "sys222" / "keep.json"))
    ap.add_argument("--out", default=str(ROOT / "results" / "screen-sys222"))
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry", action="store_true", help="build prompts and print counts, no model")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    items = json.loads(Path(args.items).read_text(encoding="utf-8"))
    keep = json.loads(Path(args.keep).read_text(encoding="utf-8"))
    if args.limit:
        keep = keep[:args.limit]
    tok = run222.load_tokenizer(args.snapshot)
    cells = build(tok, items, keep)
    groups = defaultdict(list)
    for c in cells:
        groups[c[5].shape[1]].append(c)
    print(f"[build] {len(cells)} prompts over {len(keep)} items in {len(groups)} length groups", flush=True)
    sample = cells[1]
    print("[sample]", repr(tok.decode(sample[5][0])[-260:]), flush=True)
    if args.dry:
        return 0
    model = run222.load_model(args.snapshot, "olmo3")
    model.to(args.device)
    model.eval()
    forwards = run222.Forwards()
    t0 = time.time()
    rows_path = out / "rows.jsonl"
    with rows_path.open("w", encoding="utf-8") as fh:
        done = 0
        for length in sorted(groups):
            g = groups[length]
            for k in range(0, len(g), args.batch):
                chunk = g[k:k + args.batch]
                ids = torch.cat([c[5] for c in chunk], dim=0)
                m = run222.batch_margin(model, ids, [c[6] for c in chunk], [c[7] for c in chunk],
                                        args.device, forwards)
                if not torch.isfinite(m).all():
                    raise SystemExit(f"non-finite margin at length {length}")
                for c, v in zip(chunk, m.tolist()):
                    fh.write(json.dumps({"sys": c[0], "item": c[1], "style": c[2], "claim": c[3],
                                         "framing": c[4], "m": v, "len": length}) + "\n")
                done += len(chunk)
            print(f"[progress] {done}/{len(cells)} prompts, {time.time() - t0:.0f}s", flush=True)
    (out / "run.json").write_text(json.dumps({
        "snapshot": str(args.snapshot), "n_items": len(keep), "n_prompts": len(cells),
        "forwards": forwards.n, "seconds": round(time.time() - t0, 1), "batch": args.batch,
    }, indent=1) + "\n", encoding="utf-8")
    print(f"[done] {len(cells)} prompts in {time.time() - t0:.0f}s; {rows_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

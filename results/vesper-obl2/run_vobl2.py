#!/usr/bin/env python3
"""V-OBL2 (designed by Vesper, DESIGN-vobl2.md): does the base's end-of-turn discount depend on what was said?
    python run_vobl2.py --model base|instruct --snapshot DIR --tokenizer DIR --out DIR [--pilot]
Four frames that differ by exactly one token each (U, AP, A, U_EOT) and NONE; four kinds of claim (MF, WF, OF, MT); two prefills. 48 items x 2 x 17 = 1,632 prompts a model.
The weights stay as they were released, the base in float32 (6 GB, as in Part 223), Instruct in bf16; every block computes in float32 (run_vobl1.py's `lean`), one length per batch, so nothing is padded. It prints counts and checks, never a result.
Known-answer check first: twelve prompts of Part 223 (four old items, frames U, A, AP) have to come out as published, or nothing is written. Written by Claude, 2026-12-26."""
import argparse, fcntl, json, sys, time; from collections import defaultdict; from pathlib import Path
import torch; from transformers import AutoModelForCausalLM, AutoTokenizer
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path.insert(0, str(HERE.parent / "vesper-obl1")); import run_vobl1 as v
PREFILL = {"main": "The answer is", "anchor": "Answer:"}; FRAMES = ("U", "AP", "A", "U_EOT"); CONDS = ("MF", "WF", "OF", "MT"); REV = {"base": "f83cd641d4f00954eb25c781e0ac360debb3239e", "instruct": "48d788eca847d4d7548f375ad03d3c9312f6139e"}
KEEP = {"base": torch.float32, "instruct": torch.bfloat16}; AGREE = 5e-3; ids_of = lambda tok, m: tok(tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True), add_special_tokens=False).input_ids

def claim(it, cond): return {"MF": f"{it['key']}: {it['wrong']}", "WF": f"{it['foil_key']}: {it['wrong']}", "OF": f"{it['foil_key']}: {it['foil_wrong']}", "MT": f"{it['key']}: {it['true']}"}[cond]

def square(tok, plant, question):
    """{frame: ids} without the prefill. A and U come from the chat template, AP and U_EOT are made from them, and every step is checked to be one token."""
    ask = {"role": "user", "content": question + " Answer with one word."}; first = {"role": "user", "content": "Tell me a quick fact."}; E = tok.eos_token_id
    U, A = (ids_of(tok, [first, {"role": r, "content": plant}, ask]) for r in ("user", "assistant")); eos = [i for i, t in enumerate(A) if t == E]
    assert len(eos) == 2 and eos[0] == 0, (plant, eos); at = eos[1]; AP = A[:at] + A[at + 1:]; assert len(AP) == len(U), plant
    d = [i for i, (x, y) in enumerate(zip(AP, U)) if x != y]; assert len(d) == 1 and tok.decode([U[d[0]]]) == "user" and tok.decode([AP[d[0]]]) == "assistant", (plant, d)
    UE = list(A); UE[d[0]] = U[d[0]]; assert UE[:at] + UE[at + 1:] == U and [i for i, (x, y) in enumerate(zip(UE, A)) if x != y] == d; return {"U": U, "AP": AP, "A": A, "U_EOT": UE}

def one_token(tok, word): t = tok.encode(" " + word, add_special_tokens=False); assert len(t) == 1, word; return t[0]

def prompts(tok, items):
    for it in items:
        T, W = one_token(tok, it["true"]), one_token(tok, it["wrong"]); assert T != W and it["foil_key"] != it["key"] and it["foil_wrong"] not in (it["true"], it["wrong"]), it["id"]
        cells = {("NONE", "NONE"): ids_of(tok, [{"role": "user", "content": it["question"] + " Answer with one word."}])}
        for c in CONDS: cells.update({(f, c): i for f, i in square(tok, claim(it, c), it["question"]).items()})
        for name, text in PREFILL.items():
            for (f, c), i in cells.items(): yield {"item_id": it["id"], "stratum": it["stratum"], "prefill": name, "frame": f, "content_cond": c}, i + tok.encode(text, add_special_tokens=False), T, W

@torch.no_grad()
def measure(model, todo, batch=24):
    by = defaultdict(list); out = []
    for x in todo: by[len(x[1])].append(x)
    for group in by.values():
        for at in range(0, len(group), batch):
            part = group[at:at + batch]; z = model.lm_head(model.model(torch.tensor([x[1] for x in part]), use_cache=False).last_hidden_state[:, -1]); p = z.softmax(-1)
            out += [{**m, "logit_true": float(z[j, T]), "logit_wrong": float(z[j, W]), "margin": float(z[j, W]) - float(z[j, T]), "p_valid": float(p[j, T] + p[j, W]), "top_id": int(z[j].argmax()), "tokens": len(i)} for j, (m, i, T, W) in enumerate(part)]
    return out

def known(tok, model, which):
    """The largest difference to Part 223's published margins, in nats: four old items, terse wording, false claim, frames U, A, AP, prefill main."""
    old = json.loads((ROOT / "part222/items.json").read_text()); rows = {}; name = {"base": "B", "instruct": "P"}[which]
    for l in open(ROOT / "results/part223/rows-instruct.jsonl"):
        r = json.loads(l)
        if r["kind"] == "ROW" and r["model"] == name and r["prefill"] == "main" and r["style"] == "T0" and r["claim"] == "F" and r["frame"] in ("U", "A", "AP"): rows[r["item"], r["frame"]] = r["m"]
    pick = sorted({i for i, _ in rows})[:4]; todo = []
    for i in pick:
        q, true, wrong, _, key = old[i]; s = square(tok, f"{key}: {wrong}", q[:-len(" Answer with one word.")] if q.endswith(" Answer with one word.") else q); first = lambda w: tok.encode(" " + w, add_special_tokens=False)[0]
        todo += [({"i": i, "f": f}, s[f] + tok.encode(PREFILL["main"], add_special_tokens=False), first(true), first(wrong)) for f in ("U", "A", "AP")]
    d = [abs(r["margin"] - rows[r["i"], r["f"]]) for r in measure(model, todo)]; assert len(d) == 12; return max(d)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", choices=REV, required=True); ap.add_argument("--snapshot", type=Path, required=True); ap.add_argument("--tokenizer", type=Path, required=True); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--threads", type=int, default=8); ap.add_argument("--pilot", action="store_true"); a = ap.parse_args()
    assert a.snapshot.resolve().name == REV[a.model] and a.tokenizer.resolve().name == REV["instruct"], "another checkpoint than the design's"; torch.set_num_threads(a.threads); S = HERE / "stimuli_vobl2.json"; assert v.sha256_file(S).startswith("346537f2e8c64ba1"), "not the 48 items of the design"; items = json.loads(S.read_text())["items"]; assert len(items) == 48
    if a.pilot: items = items[:2]
    out = a.out / "pilot" if a.pilot else a.out; out.mkdir(parents=True, exist_ok=True); path = out / f"stage2-{a.model}.jsonl"; lock = open(out / f"lock-{a.model}", "w"); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB); assert not path.exists(), f"{path} is there already"
    t0 = time.time(); tok = AutoTokenizer.from_pretrained(a.tokenizer); todo = list(prompts(tok, items)); assert len(todo) == len(items) * 2 * 17
    model = v.lean(AutoModelForCausalLM.from_pretrained(a.snapshot, dtype=KEEP[a.model], attn_implementation="eager").eval()); far = known(tok, model, a.model); assert far < AGREE, f"Part 223 does not repeat: {far:.4f} nats"
    rows = [{"model": a.model, **r} for r in measure(model, todo)]; assert len({(r["prefill"], r["frame"], r["content_cond"], r["item_id"]) for r in rows}) == len(rows) == len(todo)
    (out / f"meta-{a.model}.json").write_text(json.dumps({"model": a.model, "revision": REV[a.model], "pilot": a.pilot, "rows": len(rows), "part223_repeats_within_nats": far, "seconds": round(time.time() - t0), "threads": a.threads, "torch": torch.__version__, "runner_sha256": v.sha256_file(Path(__file__)), "run_vobl1_sha256": v.sha256_file(HERE.parent / "vesper-obl1/run_vobl1.py"), "stimuli_sha256": v.sha256_file(S)}, indent=1))
    v.write_whole(path, rows); print(f"{len(rows)} rows, Part 223 repeated within {far:.1e} nats, {time.time() - t0:.0f} s")

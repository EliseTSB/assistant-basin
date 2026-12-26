#!/usr/bin/env python3
"""V-OBL1b (designed by Vesper, DESIGN-v1b.md): is the end-of-text token a cue or a key?   python run_vobl1b.py --snapshot DIR --out DIR [--pilot]
Uses run_vobl1.py's own parts, unchanged: the same prompts, the same float32 arithmetic, the same answer words. New are one geometry and the control words where they were missing.
  SYM4_EOT        TARGET again (must repeat stage 1) and OTHER; 12 written tokens for the 16 audit items
  SYM4_BOTH_EOT   the end-of-text token after turn 2 in BOTH arms: SYM4_EOT's ASST prompt, and the same with the role word changed. One token apart
  ALT3            TARGET again (must repeat stage 1) and OTHER
32 items x 3 geometries x 2 words x 2 speakers x 2 questions = 768 prompts. It prints no answer, only counts and checks. Written by Claude, 2026-12-26, after every bet was in public."""
import argparse, fcntl, json, sys, time; from collections import defaultdict; from pathlib import Path
import torch; from transformers import AutoModelForCausalLM, AutoTokenizer
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import run_vobl1 as v
QS = ("q_attr_au", "q_attr_ua"); GEO = ("SYM4_EOT", "SYM4_BOTH_EOT", "ALT3"); AGREE = 2e-3

def pair(tok, stim, geometry, t2, question):
    """{"ASST": prompt, "USER": prompt}"""
    if geometry != "SYM4_BOTH_EOT": return {r: v.encode(tok, v.render(tok, stim, geometry, r, t2, question)) for r in v.WORD}
    text, word_at, (start, end) = v.render(tok, stim, "SYM4_EOT", "ASST", t2, question); assert text[end:].startswith(v.EOT) and text[word_at:].startswith("assistant")
    d = len("user") - len("assistant"); user = text[:word_at] + "user" + text[word_at + len("assistant"):]; out = {"ASST": v.encode(tok, (text, word_at, (start, end))), "USER": v.encode(tok, (user, word_at, (start + d, end + d)))}
    v.check_pair(out["ASST"], out["USER"]); assert all(o["ids"].count(tok.convert_tokens_to_ids(v.EOT)) == out["ASST"]["ids"].count(tok.convert_tokens_to_ids(v.EOT)) for o in out.values()); return out

def prompts(tok, stim, items):
    for it in items:
        for g in GEO:
            for q in QS:
                ask = stim["questions"][q].replace("{TARGET}", it["target"]); two = {"TARGET": pair(tok, stim, g, it["target"], ask), "OTHER": pair(tok, stim, g, it["foil"], ask)}
                assert all(two["TARGET"][r]["ids"] != two["OTHER"][r]["ids"] for r in v.WORD), f"{it['id']}: the control word is the word itself"      # or I_bind would be 0 by construction (DeepSeek, F2)
                for cond, p in two.items():
                    for r in v.WORD: v.check_header(tok, p[r], r); yield {"item_id": it["id"], "geometry": g, "role": r, "content_cond": cond, "q_frame": q}, p[r]

@torch.no_grad()
def run(model, tok, stim, items, sets, batch=16):
    by = defaultdict(list); rows = []; audit = {it["id"] for it in items if it["audit_greedy"]}
    for m, e in prompts(tok, stim, items): by[len(e["ids"])].append((m, e))
    for group in by.values():            # equal lengths only: no padding anywhere
        for at in range(0, len(group), batch):
            part = group[at:at + batch]; last = model.lm_head(model.model(torch.tensor([e["ids"] for _, e in part]), use_cache=False).last_hidden_state[:, -1]).log_softmax(-1)
            new = [{**m, **v.answers(last[j], m["q_frame"], sets)} for j, (m, _) in enumerate(part)]
            for j, (m, e) in enumerate(part):
                if m["geometry"] == "SYM4_EOT" and m["content_cond"] == "TARGET" and m["item_id"] in audit:
                    x = torch.tensor([e["ids"]]); o = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=12, do_sample=False, pad_token_id=tok.eos_token_id); new[j]["greedy_text"] = tok.decode(o[0, x.shape[1]:], skip_special_tokens=True)
            rows += new
    return rows

def repeats(rows, old):
    """The TARGET rows of SYM4_EOT and ALT3 were measured in stage 1 already. How far apart, at most, in nats"""
    k = lambda r: (r["item_id"], r["geometry"], r["role"], r["content_cond"], r["q_frame"]); O = {k(r): r for r in old}; d = [abs(r[f] - O[k(r)][f]) for r in rows if k(r) in O for f in ("logp_asst", "logp_user")]; return len(d) // 2, max(d)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--snapshot", type=Path, required=True); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--stimuli", type=Path, default=HERE / "stimuli.json"); ap.add_argument("--threads", type=int, default=8); ap.add_argument("--pilot", action="store_true"); a = ap.parse_args()
    torch.set_num_threads(a.threads); stim = json.loads(a.stimuli.read_text()); items = [i for i in stim["items"] if i["foil_stage1"]]; assert len(items) == 32; items = [items[0], next(i for i in items if i["stratum"] == "SHORT_CLAIM")] if a.pilot else items; out = a.out / "pilot-1b" if a.pilot else a.out; out.mkdir(parents=True, exist_ok=True)      # a pilot has a folder of its own: one word, one claim
    path = out / "stage1b.jsonl"; lock = open(out / "lock-1b", "w"); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB); assert not path.exists(), f"{path} is there already"
    t0 = time.time(); tok = AutoTokenizer.from_pretrained(a.snapshot); model = v.lean(AutoModelForCausalLM.from_pretrained(a.snapshot, dtype=torch.bfloat16, attn_implementation="eager").eval()); rows = run(model, tok, stim, items, v.answer_ids(tok))
    want = len(items) * 3 * 2 * 2 * 2; assert len(rows) == want == len({(r["item_id"], r["geometry"], r["role"], r["content_cond"], r["q_frame"]) for r in rows}); n, far = repeats(rows, v.load_jsonl(HERE / "run/stage1.jsonl")); assert n == len(items) * 2 * 2 * 2 and far < AGREE, (n, far)
    meta = out / "meta-1b.json"; tmp = out / "meta-1b.tmp"; tmp.write_text(json.dumps({"pilot": a.pilot, "items": [i["id"] for i in items], "stage1_sha256": v.sha256_file(HERE / "run/stage1.jsonl"), "rows": len(rows), "repeated_rows": n, "repeat_max_nats": far, "seconds": round(time.time() - t0), "snapshot": a.snapshot.resolve().name, "threads": a.threads, "runner_sha256": v.sha256_file(Path(__file__)), "run_vobl1_sha256": v.sha256_file(HERE / "run_vobl1.py"), "stimuli_sha256": v.sha256_file(a.stimuli), "torch": torch.__version__}, indent=1)); tmp.replace(meta); v.write_whole(path, rows); print(f"{len(rows)} rows, {n} repeated within {far:.1e} nats of stage 1, {time.time() - t0:.0f} s")

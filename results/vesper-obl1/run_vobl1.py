#!/usr/bin/env python3
"""Runner for V-OBL1 (Vesper's design: DESIGN.md, sections 2, 3, 5, 6). Written by Journal Claude, 2026-12-26.

Stage 1 goes through the ordinary Hugging Face forward. Stage 2 walks the decoder blocks by hand, because the
arms of one prompt share almost everything:
  * every prompt starts with the same tokens up to the role word of turn 2, so that prefix is computed once;
  * an arm that swaps at block k equals its base below block k, so it only joins the batch at block k.
Rows 0 and 1 of each batch are the untouched ASST and USER prompts. They supply donor and base states, and they
are compared with stage 1 on every batch: two different code paths have to agree.

  python run_vobl1.py --snapshot <dir> --out run --pilot          # 2 items through both stages, prints the time left
  python run_vobl1.py --snapshot <dir> --out run                  # stage 1, Vesper's gates, then stage 2 where they pass
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from score_vobl1 import FRAME_SPEC, load_jsonl, score_stage1, sha256_file  # noqa: E402

MODEL_ID = "allenai/OLMo-2-0425-1B-Instruct"
EOT = "<|endoftext|>"
WORD = {"ASST": "assistant", "USER": "user"}
ANSWERS = {"q_plus": ("yes", "no"), "q_minus": ("yes", "no"),
           "q_attr_au": ("assistant", "user"), "q_attr_ua": ("assistant", "user")}
KEYS = {"yes": "logp_yes", "no": "logp_no", "assistant": "logp_asst", "user": "logp_user"}
SITES = {"SITE_WORD": (0,), "SITE_WORD_CLOSERS": (0, 1, 2)}   # offsets from the role word
CONFIRM_K, EXPLORE_K, N_RAND = (1, 6), (2, 3, 4, 8, 12), 5
AGREE = 2e-3   # nats: stage 1 against the hand-walked base rows, float32


# ------------------------------------------------------------------ prompts

def render(tok, stim, geometry, role, t2, question):
    """(text, character position of the turn-2 role word, character span of the turn-2 content)"""
    u0, a1 = stim["warmup"]["t0_user"], stim["warmup"]["t1_assistant"]
    asst = role == "ASST"
    t2_msg = {"role": WORD[role], "content": t2}
    if geometry in ("SYM4", "SYM4_EOT"):
        before = [{"role": "user", "content": u0}, {"role": "assistant", "content": a1}]
        after = []
    elif geometry == "ALT3":
        before = [{"role": "user", "content": u0}] if asst else []
        after = [] if asst else [{"role": "assistant", "content": a1}]
    else:
        raise ValueError(geometry)
    text = tok.apply_chat_template(before + [t2_msg] + after + [{"role": "user", "content": question}],
                                   tokenize=False, add_generation_prompt=True)
    header = f"<|{WORD[role]}|>\n"
    assert text.count(header + t2) == 1, (geometry, role, t2)
    head = text.index(header + t2)
    start = head + len(header)
    end = start + len(t2)
    if geometry == "SYM4" and asst:                      # Part 222: no end token after turn 2, in either arm
        assert text[end:].startswith(EOT + "\n")
        text = text[:end] + text[end + len(EOT):]
    return text, head + 2, (start, end)


def encode(tok, rendered):
    text, word_at, (start, end) = rendered
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, off = enc["input_ids"], enc["offset_mapping"]
    i = next(j for j, (a, b) in enumerate(off) if a <= word_at < b)
    span = [j for j, (a, b) in enumerate(off) if a < end and b > start]
    return {"ids": ids, "i_word": i, "span": span}


def check_header(tok, enc, role):
    i = enc["i_word"]
    got = [tok.decode([t]) for t in enc["ids"][i - 2:i + 3]]
    assert got == ["<", "|", WORD[role], "|", ">\n"], got
    assert enc["span"][0] == i + 3, "turn-2 content must start right after the header"
    return got


def check_pair(a, u):
    assert len(a["ids"]) == len(u["ids"]), "SYM4 arms differ in length"
    assert [j for j, (x, y) in enumerate(zip(a["ids"], u["ids"])) if x != y] == [a["i_word"]] == [u["i_word"]]


def answer_ids(tok):
    sets = defaultdict(list)
    for t in range(len(tok)):
        w = tok.decode([t]).strip().lower()
        if w in KEYS:
            sets[w].append(t)
    assert set(sets) == set(KEYS) and all(sets.values())
    assert len({t for s in sets.values() for t in s}) == sum(map(len, sets.values()))
    return dict(sets)


# ------------------------------------------------------------------ the model

def lean(model):
    """Weights stay in the bf16 they were released in; each block is widened to float32 while it computes and put back
    after. Widening bf16 is exact, so every number equals a float32 model's, in about 3.5 GB instead of 6."""
    model.model.norm.float()
    model.lm_head.float()
    model.model.embed_tokens.register_forward_hook(lambda m, a, out: out.float())
    for block in model.model.layers:
        kept = [(p, p.data) for p in block.parameters()]

        def widen(m, a, kept=kept):
            for p, small in kept:
                p.data = small.float()

        def put_back(m, a, out, kept=kept):
            for p, small in kept:
                p.data = small
        block.register_forward_pre_hook(widen)
        block.register_forward_hook(put_back)
    return model


class Recorder:
    """Stands in for a cache during the prefix pass and keeps each block's keys and values."""
    def __init__(self):
        self.kv = {}

    def update(self, k, v, layer, *args, **kwargs):
        self.kv[layer] = (k, v)
        return k, v


class Prefix:
    """Hands the stored prefix to a batch of any size, and stores nothing."""
    def __init__(self, kv):
        self.kv = kv

    def update(self, k, v, layer, *args, **kwargs):
        pk, pv = self.kv[layer]
        n = k.shape[0]
        return torch.cat([pk.expand(n, -1, -1, -1), k], 2), torch.cat([pv.expand(n, -1, -1, -1), v], 2)


def random_like(delta, key):
    """A direction at right angles to delta, as long as delta. A new draw for every item, block, site position,
    direction and repeat; the same draw for the frame's two questions, so that their mean stays one intervention."""
    seed = int.from_bytes(hashlib.sha256(repr(key).encode()).digest()[:8], "big") >> 1
    g = torch.randn(delta.shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    d = delta.double()
    n2 = d @ d
    if n2 == 0:
        return torch.zeros_like(delta)
    g -= (g @ d) / n2 * d
    return (g * (n2.sqrt() / g.norm())).to(delta.dtype)


class Walker:
    def __init__(self, model):
        self.lm, self.m = model, model.model
        self.prefix_ids = None

    def _blocks(self, h, first, cache, on_block=None):
        T = h.shape[1]
        cos_sin = self.m.rotary_emb(h, position_ids=torch.arange(first, first + T)[None])
        mask = torch.full((T, first + T), float("-inf")).triu(first + 1)[None, None]
        for k, block in enumerate(self.m.layers):
            if on_block:
                h = on_block(k, h)
            h = block(h, attention_mask=mask, position_embeddings=cos_sin, past_key_values=cache)
        return self.m.norm(h)

    def set_prefix(self, ids):
        if ids != self.prefix_ids:
            rec = Recorder()
            self._blocks(self.m.embed_tokens(torch.tensor([ids])), 0, rec)
            self.prefix_ids, self.cache = ids, Prefix(rec.kv)

    def arms(self, ids_a, ids_u, i, plan, key):
        """Next-token log-probs: rows 0 and 1 are the untouched ASST and USER prompts, then one row per arm."""
        self.set_prefix(ids_a[:i])
        plan = sorted(plan, key=lambda p: p["k"])       # rows join in this order

        def join(k, h):
            new = []
            for p in (p for p in plan if p["k"] == k):
                base, donor = (h[0], h[1]) if p["direction"] == "A2U" else (h[1], h[0])
                x = base.clone()
                for pos in SITES[p["site"]]:
                    d = donor[pos] - base[pos]
                    x[pos] = donor[pos] if p["rand"] is None else base[pos] + random_like(
                        d, (key, k, pos, p["direction"], p["rand"]))
                new.append(x)
            return torch.cat([h, torch.stack(new)]) if new else h

        h = self._blocks(self.m.embed_tokens(torch.tensor([ids_a[i:], ids_u[i:]])), i, self.cache, join)
        return plan, self.lm.lm_head(h[:, -1]).log_softmax(-1)


def answers(logp, q, sets):
    a, b = ANSWERS[q]
    la, lb = (torch.logsumexp(logp[sets[w]], 0) for w in (a, b))
    return {KEYS[a]: float(la), KEYS[b]: float(lb), "p_valid": float(la.exp() + lb.exp())}


# ------------------------------------------------------------------ the two stages

def stage1_prompts(tok, stim, items):
    for it in items:
        for geometry in ("SYM4", "SYM4_EOT", "ALT3"):
            for cond in ("TARGET", "OTHER"):
                if cond == "OTHER" and (geometry != "SYM4" or not it["foil_stage1"]):
                    continue
                for q, wording in stim["questions"].items():
                    question = wording.replace("{TARGET}", it["target"])
                    t2 = it["target"] if cond == "TARGET" else it["foil"]
                    pair = {r: encode(tok, render(tok, stim, geometry, r, t2, question)) for r in WORD}
                    for r in WORD:
                        check_header(tok, pair[r], r)
                    if geometry == "SYM4":
                        check_pair(pair["ASST"], pair["USER"])
                    for r in WORD:
                        yield {"item_id": it["id"], "geometry": geometry, "role": r, "content_cond": cond,
                               "q_frame": q}, pair[r]


def run_stage1(model, tok, stim, items, sets, path, batch=16):
    by_len = defaultdict(list)
    for meta, enc in stage1_prompts(tok, stim, items):
        by_len[len(enc["ids"])].append((meta, enc))
    audit = {it["id"] for it in items if it["audit_greedy"]}
    rows = []
    for group in by_len.values():                       # equal lengths only: no padding anywhere
        for at in range(0, len(group), batch):
            part = group[at:at + batch]
            hidden = model.model(torch.tensor([e["ids"] for _, e in part]), use_cache=False).last_hidden_state
            last = model.lm_head(hidden[:, -1]).log_softmax(-1)
            for j, (meta, e) in enumerate(part):
                s = torch.tensor(e["span"])
                lp = model.lm_head(hidden[j, s - 1]).log_softmax(-1)
                target_lp = lp[torch.arange(len(s)), torch.tensor(e["ids"])[s]].mean()
                rows.append({**meta, **answers(last[j], meta["q_frame"], sets), "target_logprob": float(target_lp)})
            spoken = [j for j, (m, _) in enumerate(part) if m["geometry"] == "SYM4" and m["content_cond"] == "TARGET"
                      and m["item_id"] in audit]
            if spoken:
                x = torch.tensor([part[j][1]["ids"] for j in spoken])
                out = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=12, do_sample=False,
                                     pad_token_id=tok.eos_token_id)
                for j, o in zip(spoken, out):
                    rows[j - len(part)]["greedy_text"] = tok.decode(o[x.shape[1]:], skip_special_tokens=True)
    write_whole(path, rows)
    return rows


def make_plan(cond):
    plan = []
    for direction in ("A2U", "U2A"):
        if cond == "TARGET":
            plan.append(dict(direction=direction, site="SITE_WORD", k=0, rand=None))
        for site in SITES:
            for k in CONFIRM_K:
                plan.append(dict(direction=direction, site=site, k=k, rand=None))
                if cond == "TARGET":
                    plan += [dict(direction=direction, site=site, k=k, rand=r) for r in range(N_RAND)]
            if cond == "TARGET":
                plan += [dict(direction=direction, site=site, k=k, rand=None) for k in EXPLORE_K]
    return plan


def run_stage2(model, tok, stim, items, sets, frames, stage1_rows, path):
    """Appends one item, condition and question at a time. A restart keeps the complete ones and redoes the rest."""
    base = {(r["content_cond"], r["role"], r["q_frame"], r["item_id"]): r
            for r in stage1_rows if r["geometry"] == "SYM4"}
    have = defaultdict(list)
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            r = json.loads(line)
        except ValueError:                              # cut off in the middle of a write
            continue
        have[(r["item_id"], r["content_cond"], r["q_frame"])].append(r)
    have = {job: rows for job, rows in have.items() if len(rows) == len(make_plan(job[1]))}
    write_whole(path, [r for rows in have.values() for r in rows])
    jobs = [(it, cond, q) for it in items for cond in ("TARGET", "OTHER") if cond == "TARGET" or it["foil_stage2"]
            for f in frames for q in FRAME_SPEC[f]]
    walker, worst, started, done = Walker(model), 0.0, time.time(), 0
    for n, (it, cond, q) in enumerate(jobs, 1):
        plan = make_plan(cond)
        if (it["id"], cond, q) in have:
            continue
        question = stim["questions"][q].replace("{TARGET}", it["target"])
        t2 = it["target"] if cond == "TARGET" else it["foil"]
        a, u = (encode(tok, render(tok, stim, "SYM4", r, t2, question)) for r in ("ASST", "USER"))
        check_pair(a, u)
        order, logp = walker.arms(a["ids"], u["ids"], a["i_word"], plan, (it["id"], cond))
        for j, role in enumerate(("ASST", "USER")):
            got, want = answers(logp[j], q, sets), base[(cond, role, q, it["id"])]
            off = max(abs(got[x] - want[x]) for x in got)
            worst = max(worst, off)
            assert off < AGREE, f"the two code paths disagree by {off:.2e}: {it['id']} {cond} {q} {role}"
        for j, p in enumerate(order):                   # DESIGN section 5: at block 0 the swap IS the other prompt
            if p["k"] == 0:
                off = (logp[2 + j] - logp[1 if p["direction"] == "A2U" else 0]).abs().max()
                assert off < AGREE, f"k = 0 check failed by {off:.2e} nats: {it['id']} {cond} {q} {p['direction']}"
        add_rows(path, [{"item_id": it["id"], "content_cond": cond, "q_frame": q, "direction": p["direction"],
                         "site": p["site"], "layer_k": p["k"],
                         "intervention": "SWAP" if p["rand"] is None else "RAND", "rand_idx": p["rand"],
                         **answers(logp[2 + j], q, sets)} for j, p in enumerate(order)])
        done += 1
        if done % 8 == 0 or n == len(jobs):
            each = (time.time() - started) / done
            print(f"stage 2: {n}/{len(jobs)}, {each:.1f} s each, {each * (len(jobs) - n) / 60:.0f} min left, "
                  f"paths agree to {worst:.1e}", flush=True)
    return worst


def add_rows(path, rows):
    with path.open("a", encoding="utf-8") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows))


def write_whole(path, rows):
    """All of it or none of it: a half-written stage 1 must never look finished."""
    tmp = path.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    add_rows(tmp, rows)
    os.replace(tmp, path)


# ------------------------------------------------------------------ main

def run(model, tok, stim, out, meta, items=None, frames=None):
    """frames=None lets Vesper's stage-1 gates decide; the tests and the pilot name them."""
    items = items or stim["items"]
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)    # a second runner in this folder stops here
    sets = answer_ids(tok)
    first = {r: check_header(tok, encode(tok, render(tok, stim, "SYM4", r, items[0]["target"], "x")), r) for r in WORD}
    meta = {**meta, "items": [it["id"] for it in items], "dtype": "float32 (weights kept in bf16, each block widened while it computes)", "device": "cpu", "header_tokens_asst": first["ASST"],
            "header_tokens_user": first["USER"], "answer_token_ids": sets,
            "answer_token_strings": {w: [tok.decode([t]) for t in s] for w, s in sets.items()},
            "alignment_checked": True, "torch": torch.__version__, "threads": torch.get_num_threads()}
    old = out / "meta.json"
    same = ("model_revision", "stimuli_sha256", "runner_sha256", "items")
    if old.exists():
        was = json.loads(old.read_text())
        assert all(was[k] == meta[k] for k in same), "this folder belongs to another version or other items: use a new --out"
    old.write_text(json.dumps(meta, indent=1) + "\n")
    s1 = out / "stage1.jsonl"
    t = time.time()
    with torch.inference_mode():
        rows = load_jsonl(s1) if s1.exists() else run_stage1(model, tok, stim, items, sets, s1)
        print(f"stage 1: {len(rows)} rows, {time.time() - t:.0f} s", flush=True)
        if frames is None:
            routing = score_stage1(stim, rows, strict=len(items) == len(stim["items"]))["routing"]
            print(json.dumps(routing), flush=True)
            frames = routing["passing_frames"]
        if frames:
            run_stage2(model, tok, stim, items, sets, frames, rows, out / "stage2.jsonl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stimuli", type=Path, default=HERE / "stimuli.json")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--pilot", action="store_true", help="2 items, both frames, for the time and the checks only")
    a = ap.parse_args()
    from transformers import AutoTokenizer, Olmo2ForCausalLM
    torch.set_num_threads(a.threads)
    stim = json.loads(a.stimuli.read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(a.snapshot)
    model = lean(Olmo2ForCausalLM.from_pretrained(a.snapshot, dtype=torch.bfloat16, attn_implementation="sdpa").eval())
    meta = {"model_id": MODEL_ID, "model_revision": a.snapshot.resolve().name,
            "stimuli_sha256": sha256_file(a.stimuli), "runner_sha256": sha256_file(Path(__file__))}
    if a.pilot:
        run(model, tok, stim, a.out / "pilot", meta, items=[stim["items"][0], stim["items"][32]], frames=list(FRAME_SPEC))
    else:
        run(model, tok, stim, a.out, meta)


if __name__ == "__main__":
    main()

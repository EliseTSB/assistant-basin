#!/usr/bin/env python3
"""part_check.py: the parts of PROCEDURE.md a script can check.

  part_check.py prelaunch NN   before any run: the design follows templates/PART-DESIGN.md, its size is multiplied
                               out, a run over about 5 minutes carries a measured optimization pass, and the design and
                               its predictions are on public main
  part_check.py publish NN     before the results merge to main: every registered prediction has a verdict in
                               results/partNN/README.md, the README records its cold check, every path it cites exists
                               and is committed, and it names no local path
  part_check.py kernel --reference REF.json --candidate CAND.json [--min-margin 0.5]
                               the kernel-agreement check: a candidate decode (tools/kernel_reference.py on the card)
                               follows the CPU float32 reference's greedy token path at every position where the
                               reference's top-two margin is at least --min-margin; a divergence at a near-tie passes
                               with a note. prelaunch runs the same check on the design's `Kernel check: <path>` line
                               whenever its Method names the A770 or xpu (added 2026-11-03 after Part 178 found the
                               Arc's bf16 SDPA kernel leaving the CPU path past 64 keys).

NN is the part id as file names write it (115, 109b). Exit 0 = every check passed, 1 = a check failed (each failure is
printed), 2 = usage error. --repo picks the checkout (default: the one this file is in). --no-fetch skips
`git fetch origin main` (offline, tests).

Written by Claude (Opus 5.5), 2026-10-29, after Elise asked for "a checklist or procedure or something for each test
where you optimize it and follow any other useful advice we find broadly applicable over this work". A design without
the line "Procedure: v1" predates the procedure: both stages refuse it unless --legacy-ok is given, so a new design
that forgets the line does not pass silently. Things a script cannot check (whether a control is matched on the
right property, whether a sentence claims more than its table) stay in PROCEDURE.md and the cold check.
"""
import argparse, json, re, subprocess, sys
from pathlib import Path

SECTIONS = ["Question", "Prior art and existing data", "Method", "Controls", "Size", "Optimization",
            "Predictions", "Reading rules", "Limits"]
ARC = re.compile(r"\b(?:A770|xpu)\b", re.I)
KERNEL_LINE = re.compile(r"^\s*-?\s*Kernel check:\s*(\S+)", re.M | re.I)
DEFAULT_MIN_MARGIN = 0.5
PLACEHOLDER_TIME = re.compile(r"\b\d{1,2}:(?:\dx|xx)\b|\bHH:MM\b|\?\?:\?\?", re.I)
VERDICT = re.compile(r"\b(held|failed|mixed|partly held|partial|open|untestable|not tested|not testable|withdrawn|"
                     r"not read|not scored|inconclusive|void)\b", re.I)
PATH_EXT = (".md", ".py", ".json", ".jsonl", ".txt", ".sh", ".csv", ".png", ".svg", ".html", ".npz", ".pt", ".gz",
            ".log", ".yaml", ".yml", ".tsv")
# A Windows or WSL path that names the account folder. 1d3abb71 replaced it with <user> in 94 files on
# 2026-11-18; Parts 214 to 219 put it back through run records, found while publishing Part 179.
ACCOUNT_PATH = re.compile(r"(?:[A-Za-z]:(?:\\\\|\\)|/mnt/[a-z]/)Users(?:\\\\|\\|/)(?!<user>)([^\\/\"'<>\s]+)")
# Pinned by sha256 in a registered design, a scorer or a later part's outputs, so rewriting them would break a
# rescore; left as published (found 2026-12-02, card account-folder-in-results-2026-12-02).
ACCOUNT_PATH_PINNED = {"results/part214/stage0/stage0.json", "results/part214/stage1/stage1.json",
                       "results/part215/preflight-a2/preflight.json"}
LOCAL_PATH = re.compile(r"(?<![\w/.])(?:/home/|/mnt/|/tmp/|/etc/|/opt/|/Users/|/var/|/root/|~/|[A-Za-z]:\\)")
# A measured throughput: a number with a rate (per second or minute), or a count done in a stated time.
RATE = re.compile(r"\d[\d.,]*\s*[A-Za-z ]{0,40}?(?:/\s?(?:s|sec|second|min|minute|h|hour)\b|per (?:second|minute|hour|s|min)\b)"
                  r"|\d[\d.,]*\s+\w+(?: \w+){0,3} in (?:about )?\d[\d.,]*\s*(?:s|sec|seconds|min|minutes|h|hours)\b", re.I)
GENERATION_UNITS = re.compile(r"generation|answer|rollout|completion", re.I)
# Checkpoints that are NOT the lineage their repo name suggests (2026-11-17). OLMo 2 1B's `main` (a1847dff) is from a
# different training run: embedding rows correlate 0.008 with the 3.0T, 26B and Instruct checkpoints, while the real
# mid-training end, SFT's parent, is stage2-ingredient3-step23852-tokens51B (f83cd641, 1.000 with Instruct). Part 15
# found it; Parts 205, 206 and 209 then used `main` as their mid-training-end stage from the model card anyway. A design
# line that names one of these fails prelaunch unless the same line says the checkpoint is unrelated.
UNRELATED_CHECKPOINTS = [
    (re.compile(r"a1847dff|OLMo[- ]2[- ](?:0425[- ])?1B\b(?![- ](?:Instruct|SFT|DPO|RLVR))[^\n]{0,80}(?:`main`|revision main|@main)", re.I),
     "OLMo 2 1B `main` (a1847dff) is a different training run from SFT/DPO/Instruct; the mid-training end is "
     "stage2-ingredient3-step23852-tokens51B (f83cd641)"),
]
UNRELATED_ACK = re.compile(r"unrelated|different (?:training )?run|not the Instruct line", re.I)


class Report:
    def __init__(self, title):
        self.title, self.rows = title, []

    def ok(self, msg):
        self.rows.append(("ok", msg))

    def fail(self, msg):
        self.rows.append(("FAIL", msg))

    def check(self, cond, ok_msg, fail_msg):
        (self.ok if cond else self.fail)(ok_msg if cond else fail_msg)
        return cond

    @property
    def failed(self):
        return [m for s, m in self.rows if s == "FAIL"]

    def print(self):
        print(self.title)
        for s, m in self.rows:
            print(f"  {s:4}  {m}")
        n = len(self.failed)
        print(f"{'FAILED' if n else 'PASSED'}: {n} of {len(self.rows)} checks failed" if n else
              f"PASSED: all {len(self.rows)} checks")


def git(repo, *args, check=True):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=check)


def find_design(repo, pid):
    """PARTNN-DESIGN.md at the root, or partNN/DESIGN.md (the folder layout Parts 215 to 218 use). Before 2026-11-22
    only the root name was found, so a folder-layout design failed prelaunch at the first check and every launch went
    out on an override that also skipped the design's structural checks."""
    want = f"PART{pid.upper()}-DESIGN.md"
    for p in repo.glob("PART*-DESIGN.md"):
        if p.name.upper() == want.upper():
            return p
    folder = repo / f"part{pid.lower()}" / "DESIGN.md"
    if folder.is_file():
        return folder
    return None


def sections(text):
    """{heading: body} for every '## ' heading; the body runs to the next '## ' heading."""
    out, cur, fence = {}, None, None
    for line in text.splitlines():
        f = re.match(r"^\s*(```|~~~)", line)
        if f:
            fence = None if fence == f.group(1) else (fence or f.group(1))
        m = None if fence or f else re.match(r"^## (.+?)\s*$", line)
        if m:
            cur = m.group(1)
            out[cur] = []
        elif cur is not None:
            out[cur].append(line)
    return {k: "\n".join(v).strip() for k, v in out.items()}


def predictions_section(repo_text, pid):
    """Every PREDICTIONS.md section whose heading is '## Part <pid>' (not '## Part <pid>b'), joined."""
    parts, keep = [], False
    head = re.compile(rf"^## Part {re.escape(pid)}\b", re.I)
    for line in repo_text.splitlines():
        if line.startswith("## "):
            keep = bool(head.match(line))
        if keep:
            parts.append(line)
    return "\n".join(parts)


def pred_ids(text, pid):
    return sorted(set(m.group(0) for m in re.finditer(rf"(?<![\w.]){re.escape(pid)}\.[A-Za-z0-9]+\b", text, re.I)),
                  key=lambda s: (len(s), s))


def parse_size(body):
    total = re.search(r"Total:\s*(\d[\d,]*(?:\.\d+)?)\s*(million|thousand)?\s+([A-Za-z][\w -]*)", body, re.I)
    mins = re.search(r"about\s+([\d.,]+)\s*(minutes?|mins?|hours?|h)\b", body, re.I)
    count, unit = None, ""
    if total:
        count = float(total.group(1).replace(",", "")) * {"million": 1e6, "thousand": 1e3}.get((total.group(2) or "").lower(), 1)
        count, unit = int(round(count)), total.group(3)
    minutes = None
    if mins:
        v = float(mins.group(1).replace(",", ""))
        minutes = v * 60 if mins.group(2).lower().startswith("h") else v
    return count, unit, minutes


def model_slug(model_id):
    """'Qwen/Qwen3.5-0.8B' -> 'qwen-qwen3.5-0.8b', the stem of a reference file's name."""
    return re.sub(r"[^a-z0-9.]+", "-", str(model_id).lower()).strip("-")


def default_reference_path(model_id):
    """Where the CPU float32 reference for a model lives when a candidate names none."""
    return f"results/kernel-reference/{model_slug(model_id)}-cpu-float32.json"


def load_record(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def kernel_check(reference, candidate, min_margin=DEFAULT_MIN_MARGIN, title="part_check kernel"):
    """Compare a candidate decode with the reference, prompt by prompt and batch size by batch size: the first position
    where the tokens differ fails when the reference's top-two margin there is at least min_margin, and passes with a
    note when it is below (a near-tie; later positions are conditioned on a different prefix and are not compared)."""
    r = Report(title)
    missing = object()
    for key in ("model", "revision", "prompt_sha256", "new_tokens"):
        rv, cv = reference.get(key, missing), candidate.get(key, missing)
        # A revision of None is a local folder (tests); the pair must still agree, and the key must be present.
        r.check(rv is not missing and cv is not missing and rv == cv,
                f"{key} matches ({'unpinned' if rv is None else rv})",
                f"{key} differs: reference {'absent' if rv is missing else repr(rv)}, "
                f"candidate {'absent' if cv is missing else repr(cv)}")
    if reference.get("argmax_agrees") is False:
        r.fail("the reference is not a pure greedy decode (a token was not the raw argmax): regenerate it")
    if r.failed:
        return r
    batches = [b for b in reference.get("runs", {}) if b in candidate.get("runs", {})]
    if not r.check(bool(batches), "batch sizes compared: " + ", ".join(batches), "no batch size is in both records"):
        return r
    for b in batches:
        ref_rows = {int(e["prompt"]): e for e in reference["runs"][b]}
        cand_rows = {int(e["prompt"]): e for e in candidate["runs"][b]}
        for i in sorted(ref_rows):
            if i not in cand_rows:
                r.fail(f"batch {b} prompt {i}: missing from the candidate")
                continue
            rt, ct, rm = ref_rows[i]["tokens"], cand_rows[i]["tokens"], ref_rows[i]["margins"]
            n = min(len(rt), len(ct))
            pos = next((p for p in range(n) if rt[p] != ct[p]), None)
            if pos is None and len(rt) != len(ct):
                pos = n
            if pos is None:
                r.ok(f"batch {b} prompt {i}: agrees with the reference on all {len(rt)} positions")
                continue
            margin = rm[pos] if pos < len(rm) else None
            ref_tok = rt[pos] if pos < len(rt) else "end"
            cand_tok = ct[pos] if pos < len(ct) else "end"
            if margin is None:
                r.fail(f"batch {b} prompt {i}: the candidate continues past the reference's end at position {pos}")
            elif margin >= min_margin:
                r.fail(f"batch {b} prompt {i}: leaves the reference at position {pos}, where the reference margin is "
                       f"{margin:.3f} (at least {min_margin:g}): token {cand_tok} against {ref_tok}")
            else:
                r.ok(f"batch {b} prompt {i}: near-tie divergence at position {pos} (reference margin {margin:.3f}, "
                     f"under {min_margin:g}); later positions not compared")
    return r


def design_kernel_check(repo, text, method, legacy_ok, min_margin, r):
    """prelaunch's part: when the Method names the A770 or xpu, the design's 'Kernel check: <path>' record must pass
    against its own 'reference' path, else results/kernel-reference/<model-slug>-cpu-float32.json."""
    if not ARC.search(method):
        r.ok("Method does not name the A770 or xpu; no kernel check needed")
        return
    line = KERNEL_LINE.search(text)
    if line is None:
        r.check(legacy_ok, "kernel check: none; skipped by --legacy-ok",
                "Method names the A770 or xpu but the design has no 'Kernel check: <path>' line: decode the registered "
                "prompts on the card with tools/kernel_reference.py and compare them with the CPU float32 reference "
                "(tools/part_check.py kernel; PROCEDURE.md section 6)")
        return
    # 2026-12-03 (Part 222): every results/....json path on the line is a candidate (a part on two models names
    # two), not only the first word; and a candidate made on the Windows job runner records its reference with
    # backslashes, which is normalised before it is opened here.
    rest = text[line.start():].splitlines()
    cands = re.findall(r"results[/\\][^\s`'\",;]+?\.json", "\n".join(rest[:3]))
    if not cands:
        cands = [line.group(1).strip("`'\"").rstrip(".,;")]
    for cand_rel in dict.fromkeys(cands):
        try:
            cand = load_record(repo / cand_rel)
            ref_rel = (cand.get("reference") or default_reference_path(cand.get("model", ""))).replace("\\", "/")
            ref = load_record(repo / ref_rel)
        except (OSError, ValueError) as exc:
            r.check(legacy_ok, f"kernel check {cand_rel}: unreadable ({exc}); skipped by --legacy-ok",
                    f"kernel check {cand_rel}: cannot read the candidate or its reference: {exc}")
            continue
        sub = kernel_check(ref, cand, min_margin)
        if sub.failed:
            r.check(legacy_ok, f"kernel check {cand_rel} against {ref_rel} FAILS ({sub.failed[0]}); skipped by --legacy-ok",
                    f"kernel check {cand_rel} against {ref_rel}: {sub.failed[0]}")
        else:
            notes = sum("near-tie" in m for _, m in sub.rows)
            r.ok(f"kernel check {cand_rel} against {ref_rel}: the candidate follows the reference at every position where "
                 f"its margin is at least {min_margin:g}" + (f" ({notes} near-tie divergences)" if notes else ""))


def prelaunch(repo, pid, fetch=True, legacy_ok=False, min_margin=DEFAULT_MIN_MARGIN):
    r = Report(f"part_check prelaunch {pid} ({repo})")
    design = find_design(repo, pid)
    if not r.check(design is not None, f"design {design.name if design else ''}",
                   f"no PART{pid.upper()}-DESIGN.md (start from templates/PART-DESIGN.md)"):
        return r
    text = design.read_text(encoding="utf-8")
    head = "\n".join(text.splitlines()[:15])
    v1 = re.search(r"^Procedure: v1\b", head, re.M)
    if not v1:
        r.check(legacy_ok, "legacy design (no 'Procedure: v1'); checks skipped by --legacy-ok",
                "no 'Procedure: v1' line in the first 15 lines: a new design starts from templates/PART-DESIGN.md "
                "(an older design launches only with --legacy-ok)")
        return r
    r.check(re.search(r"^Registered \d{4}-\d{2}-\d{2} \d{2}:\d{2} CT", head, re.M | re.I) is not None,
            "Registered line with date and time", "no 'Registered YYYY-MM-DD HH:MM CT' line near the top")
    r.check("{{" not in text, "no unfilled template text", "unfilled template text: " +
            "; ".join(sorted(set(re.findall(r"\{\{[^}\n]{0,40}", text)))[:3]))
    sec = sections(text)
    missing = [s for s in SECTIONS if not sec.get(s)]
    r.check(not missing, f"all {len(SECTIONS)} sections present and filled",
            "missing or empty sections: " + ", ".join(missing))
    controls = sec.get("Controls", "")
    r.check(re.search(r"random|matched|Not used:", controls, re.I) is not None,
            "Controls name the random or matched controls (or say which are not used)",
            "Controls: no random or matched control and no 'Not used:' line")
    r.check(re.search(r"gate|positive control", controls, re.I) is not None,
            "Controls name a gate or positive control", "Controls: no 'Gate:' line (or 'No gate: <reason>')")
    # Markdown emphasis is stripped before the Size checks: a design that bolds its labels ("- **Total:** ...") is
    # the same line to a reader (papercut 2026-11-12 0003, a design worker's bolded Total and Pilot read as missing).
    size_text = re.sub(r"\*\*|__", "", sec.get("Size", ""))
    count, unit, minutes = parse_size(size_text)
    size_ok = r.check(count is not None and minutes is not None and count > 0 and minutes > 0,
                      f"Size: Total {count:,} {unit.strip()}, about {minutes:g} minutes" if count is not None
                      and minutes is not None else "",
                      "Size: no 'Total: N <unit>, about M minutes' line with N and M above zero")
    r.check(re.search(r"smallest effect", size_text, re.I) is not None,
            "Size names the smallest effect worth knowing", "Size: no 'Smallest effect worth knowing' line")
    pilot = re.search(r"^\s*-?\s*Pilot:\s*(.*)$", size_text, re.M | re.I)
    big = size_ok and (minutes > 60 or (count > 1000 and GENERATION_UNITS.search(unit) is not None))
    if not pilot:
        r.fail("Size: no 'Pilot:' line")
    elif big:
        r.check(not re.match(r"not needed", pilot.group(1), re.I), "Size: a pilot is planned for a big run",
                "Size: over 1,000 generations or one GPU-hour, but the pilot says 'not needed'")
    else:
        r.ok("Size: Pilot line present")
    opt = sec.get("Optimization", "")
    if size_ok and minutes > 5:
        r.check(re.search(r"Bound resource:\s*\S", opt) is not None, "Optimization names the bound resource",
                "Optimization: no 'Bound resource:' line")
        meas = re.search(r"Measured:\s*(.*)", opt)
        r.check(meas is not None and RATE.search(meas.group(1)) is not None and not
                re.match(r"\s*(n/?a|not measured|none)", meas.group(1), re.I),
                "Optimization: a measured throughput", "Optimization: a run over 5 minutes needs 'Measured:' with a "
                "rate on real rows (e.g. '2.0 answers/s at batch 64', or '6,736 rows in 145 s')")
        r.check(re.search(r"\b(taken|declined)\b", opt, re.I) is not None, "Optimization: levers taken or declined",
                "Optimization: no lever marked 'taken' or 'declined'")
    elif size_ok:
        r.ok("Optimization: run under 5 minutes, no measurement required")
    ids = pred_ids(sec.get("Predictions", ""), pid)
    r.check(bool(ids), f"Predictions: {len(ids)} numbered ({', '.join(ids)})",
            f"Predictions: no numbered predictions like {pid}.1")
    preds_path = repo / "PREDICTIONS.md"
    psec = predictions_section(preds_path.read_text(encoding="utf-8"), pid) if preds_path.exists() else ""
    r.check(bool(psec), "PREDICTIONS.md has the part's section", f"PREDICTIONS.md: no '## Part {pid}' section")
    absent = sorted(set(ids) - set(pred_ids(psec, pid)))
    r.check(not absent, "every prediction id is in PREDICTIONS.md", "not in PREDICTIONS.md: " + ", ".join(absent))
    stale = sorted(set(PLACEHOLDER_TIME.findall(text + "\n" + psec)))
    r.check(not stale, "no typed placeholder times", "placeholder times (use `date` or a message id): " +
            ", ".join(stale))
    bad_ckpt = [(i + 1, why) for i, line in enumerate(text.splitlines()) for rx, why in UNRELATED_CHECKPOINTS
                if rx.search(line) and not UNRELATED_ACK.search(line)]
    r.check(not bad_ckpt, "no checkpoint from an unrelated run used as a lineage stage",
            "; ".join(f"design line {n}: {why} (say 'unrelated' on that line if it is meant)" for n, why in bad_ckpt[:3]))
    design_kernel_check(repo, text, sec.get("Method", ""), legacy_ok, min_margin, r)
    if fetch:
        f = git(repo, "fetch", "-q", "origin", "main", check=False)
        if f.returncode:
            hint = (" (a read-only git dir, e.g. a worker sandbox: run with --no-fetch there; the registration checks"
                    " below can only pass on the host after tools/register_public.py)"
                    if "Read-only file system" in f.stderr else "")
            r.fail("git fetch origin main failed: " + f.stderr.strip()[:120] + hint)
    rel = design.relative_to(repo).as_posix()
    reg = git(repo, "show", f"origin/main:{rel}", check=False)
    if r.check(reg.returncode == 0, f"registered: {rel} is on origin/main",
               f"not registered: {rel} is not on origin/main (tools/register_public.py)"):
        r.check(reg.stdout == text, "registered: the design matches its copy on origin/main",
                "the design differs from its registered copy on origin/main: register the amendment before launching "
                f"(git diff origin/main -- {rel})")
    pub = git(repo, "show", "origin/main:PREDICTIONS.md", check=False)
    pub_sec = predictions_section(pub.stdout, pid) if pub.returncode == 0 else ""
    pub_missing = sorted(set(ids) - set(pred_ids(pub_sec, pid)))
    if r.check(bool(pub_sec) and not pub_missing, "registered: the predictions are on origin/main",
               "not registered: origin/main's PREDICTIONS.md lacks " + (", ".join(pub_missing) or f"Part {pid}")):
        r.check(pub_sec.strip() == psec.strip(), "registered: the part's PREDICTIONS.md section matches origin/main",
                "the part's PREDICTIONS.md section differs from origin/main: register the change before launching")
    return r


def cited_paths(text):
    """Path-like tokens: every whitespace-separated token inside backticks (so a backticked command's file arguments
    count), plus bare results/... and partNN/... paths in plain text."""
    toks = []
    for m in re.finditer(r"`([^`]+)`", text):
        toks += m.group(1).split()
    toks += re.findall(r"(?<![\w/`.-])((?:results|part\d+[a-z]?|tools|templates)/[\w./-]*[\w/])", text)
    for tok in toks:
        tok = tok.strip("\"'").rstrip(".,;:)")
        # ^ and ( mark a formula such as tau_3/1^(L), which registered prediction text quotes verbatim (Part 213)
        if not tok or not re.search(r"\w", tok) or tok.startswith(("http", "-")) or any(c in tok for c in "*{}<>$|=\\^("):
            continue
        if "/" in tok or tok.endswith(PATH_EXT):
            yield tok


MODEL_ID = re.compile(r"^(?!(?:results|tools|templates|part\d+[a-z]?)/)[A-Za-z][\w.-]*/[\w.-]*[A-Z0-9][\w.-]*$")


def looks_like_model_id(tok):
    """A missing `org/Name` token with no file extension and a digit or capital in the name, such as
    `allenai/OLMo-2-0425-1B` or `Qwen/Qwen3.5-4B`: a Hugging Face model id, not a repo path (Part 209, 2026-11-19).
    Only consulted for tokens that do not exist, so a real relative path is still checked as a path."""
    return bool(MODEL_ID.match(tok)) and not tok.endswith(PATH_EXT)


def verdict_rows(lines, pred_id):
    """Table rows whose first cell is exactly the id; returns their last non-empty cells."""
    out = []
    for ln in lines:
        if not ln.lstrip().startswith("|"):
            continue
        cells = [c.strip().strip("*").strip() for c in ln.strip().strip("|").split("|")]
        if cells and cells[0].lower() == pred_id.lower():
            filled = [c for c in cells[1:] if c]
            out.append(filled[-1] if filled else "")
    return out


def publish(repo, pid, legacy_ok=False, results=None):
    r = Report(f"part_check publish {pid} ({repo})")
    design = find_design(repo, pid)
    v1 = design is not None and re.search(r"^Procedure: v1\b", "\n".join(
        design.read_text(encoding="utf-8").splitlines()[:15]), re.M)
    if not v1:
        r.check(legacy_ok, "legacy part; checks skipped by --legacy-ok",
                "the design has no 'Procedure: v1' line (an older part publishes only with --legacy-ok)")
        return r
    # results/partNN is the layout; --results names another folder for a part whose runner wrote elsewhere
    # (Part 218 writes results218-v4/ at the top level; its public runner defaults there, so the folder stays).
    rdir = repo / results if results else repo / "results" / f"part{pid.lower()}"
    readme = rdir / "README.md"
    if not r.check(readme.exists(), f"{readme.relative_to(repo)} exists", f"no {readme.relative_to(repo)} "
                   "(start from templates/RESULTS-README.md)"):
        return r
    text = readme.read_text(encoding="utf-8")
    blank = re.findall(r"\{\{[^}]*\}\}|⟦[^⟧]*⟧?", text)                  # ⟦ ⟧: a draft's undecided spots
    r.check(not blank, "no unfilled template text", "unfilled template text in the README: " + ", ".join(blank[:12]))
    preds_path = repo / "PREDICTIONS.md"
    psec = predictions_section(preds_path.read_text(encoding="utf-8"), pid) if preds_path.exists() else ""
    ids = pred_ids(psec, pid)
    r.check(bool(ids), f"{len(ids)} registered predictions", f"PREDICTIONS.md: no ids under '## Part {pid}'")
    lines = text.splitlines()
    no_verdict = [i for i in ids if not any(VERDICT.search(cell) for cell in verdict_rows(lines, i))]
    r.check(not no_verdict, "every registered prediction has a verdict in the last cell of its table row",
            "no verdict (held, failed, mixed, untestable...) in the last cell of a table row whose first cell is: " +
            ", ".join(no_verdict))
    # Parts 222 and 223 were published with every row of PREDICTIONS.md still "pending": this check read the README only.
    pending = [i for i in ids if re.search(rf"^\|\s*\**{re.escape(i)}\**\s*\|.*\|\s*pending\s*\|\s*$", psec, re.M | re.I)]
    r.check(not pending, "no row of this part in PREDICTIONS.md is still pending",
            "PREDICTIONS.md still says pending in the verdict cell of: " + ", ".join(pending))
    cold = re.search(r"^Cold check:\s*(.*)$", text, re.M | re.I)
    r.check(cold is not None and cold.group(1).strip() != "" and not
            re.match(r"(pending|todo|tbd|none|not yet)\b", cold.group(1).strip(), re.I),
            "a 'Cold check:' line recording a finished check",
            "no finished 'Cold check:' line (reader, date, findings, commit; 'pending' does not count)")
    local = sorted(set(m.group(0) for m in LOCAL_PATH.finditer(text)))
    stale = sorted(set(PLACEHOLDER_TIME.findall(text)))
    r.check(not stale, "no typed placeholder times", "placeholder times: " + ", ".join(stale))
    tracked = set(git(repo, "ls-files").stdout.splitlines())
    missing, uncommitted = [], []
    for tok in sorted(set(cited_paths(text))):
        if LOCAL_PATH.match(tok):
            continue
        if tok.startswith("/") or ".." in Path(tok).parts:
            local.append(tok)
            continue
        cands = [repo / tok, rdir / tok]
        hit = next((c for c in cands if c.exists()), None)
        if hit is None:
            named = [p for p in rdir.rglob(Path(tok).name)] if "/" not in tok else []
            if named or looks_like_model_id(tok):
                continue
            missing.append(tok)
            continue
        try:
            rel = hit.resolve().relative_to(repo.resolve()).as_posix()
        except ValueError:
            local.append(tok)
            continue
        if hit.is_dir():
            if not any(t.startswith(rel.rstrip("/") + "/") for t in tracked):
                uncommitted.append(tok)
        elif rel not in tracked and git(repo, "check-ignore", "-q", rel, check=False).returncode != 0:
            uncommitted.append(tok)
    r.check(not local, "no local or out-of-repo paths", "local or out-of-repo paths in a public README: " +
            ", ".join(sorted(set(local))[:8]))
    r.check(not missing, "every cited path exists", "cited but missing: " + ", ".join(missing[:8]))
    r.check(not uncommitted, "every cited path is committed (or gitignored and local by design)",
            "cited but not committed: " + ", ".join(uncommitted[:8]) +
            " (on disk but not in git: commit them before publishing; a worker briefed not to commit reports this"
            " line as expected and leaves the commit to its parent)")
    named = []
    for f in sorted(rdir.rglob("*")):
        if not f.is_file() or f.stat().st_size > 50_000_000 or f.relative_to(repo).as_posix() in ACCOUNT_PATH_PINNED:
            continue
        try:
            if ACCOUNT_PATH.search(f.read_text(encoding="utf-8", errors="ignore")):
                named.append(str(f.relative_to(repo)))
        except OSError:
            continue
    r.check(not named, "no result file names the Windows account folder",
            "result files name the Windows account folder (replace it with <user>, as 1d3abb71 did): " +
            ", ".join(named[:8]))
    return r


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stage", choices=["prelaunch", "publish", "kernel"])
    ap.add_argument("part", nargs="?")
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--no-fetch", action="store_true")
    ap.add_argument("--legacy-ok", action="store_true")
    ap.add_argument("--results", help="publish: the results folder, relative to the repo, when it is not results/partNN")
    ap.add_argument("--reference", help="kernel: the CPU float32 record from tools/kernel_reference.py")
    ap.add_argument("--candidate", help="kernel: the record decoded on the device and kernel under test")
    ap.add_argument("--min-margin", type=float, default=DEFAULT_MIN_MARGIN,
                    help="a divergence where the reference's top-two margin is below this is a near-tie, not a fault")
    a = ap.parse_args(argv)
    repo = Path(a.repo)
    if a.stage == "kernel":
        if not a.reference or not a.candidate:
            print("kernel needs --reference REF.json and --candidate CAND.json", file=sys.stderr)
            return 2
        try:
            rep = kernel_check(load_record(a.reference), load_record(a.candidate), a.min_margin,
                               title=f"part_check kernel {a.candidate} against {a.reference}")
        except (OSError, ValueError) as exc:
            print(f"cannot read a record: {exc}", file=sys.stderr)
            return 2
        rep.print()
        print("KERNEL CHECK: " + ("FAIL" if rep.failed else "PASS"))
        return 1 if rep.failed else 0
    if not a.part or not re.fullmatch(r"\d+[a-z]?", a.part, re.I):
        print(f"part id must look like 115 or 109b, not {a.part!r}", file=sys.stderr)
        return 2
    rep = prelaunch(repo, a.part, fetch=not a.no_fetch, legacy_ok=a.legacy_ok, min_margin=a.min_margin) \
        if a.stage == "prelaunch" else publish(repo, a.part, legacy_ok=a.legacy_ok, results=a.results)
    rep.print()
    return 1 if rep.failed else 0


if __name__ == "__main__":
    sys.exit(main())

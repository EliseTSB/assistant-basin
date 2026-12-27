"""Six made-up models whose answer is known: both counts have to find it, and agree with each other."""
import json, sys, numpy as np, pytest; from pathlib import Path
HERE = Path(__file__).parent; sys.path.insert(0, str(HERE)); import second_count_2 as two, score_vobl2 as one
S = json.loads((HERE / "stimuli_vobl2.json").read_text())
NAME = {"base": {"no effect": "BASE_NO_EOT_EFFECT", "reset": "BASE_EOS_DOCUMENT_RESET", "content-free": "BASE_CONTENT_FREE_EOT_CUE", "in between": "BASE_AMBIGUOUS"}, "role word": {"no effect": "INSTRUCT_NO_ROLE_EFFECT", "bound": "INSTRUCT_CONTENT_BOUND_ROLE_DISCOUNT", "content-free": "INSTRUCT_CONTENT_FREE_ROLE_CUE", "in between": "INSTRUCT_AMBIGUOUS"}, "user turn": {"kept": "INSTRUCT_RETAINS_USER_EOS_RESET", "kept in part": "INSTRUCT_RETAINS_USER_EOT_PARTIAL", "gone": "INSTRUCT_NO_USER_EOS_RESET", "in between": "INSTRUCT_USER_EOT_AMBIGUOUS"},
        "kind": {"claim": "CLAIM_SELECTIVE", "copying": "LEXICAL_COPY_RESET", "in between": "PRIMING_VS_CLAIM_AMBIGUOUS"}, "true": {"both ways": "SYMMETRIC_OWN_TURN_DISCOUNT", "false only": "FALSE_CLAIM_SELECTIVE", "pushes true ones too": "POSITIVE_TRUE_SHIFT"}}

def make(eot, role, claim_only, shift, wf=1.2, noise=.15, seed=0):
    """eot, role: the part of what a turn moves that the token / the role word takes away. claim_only: a bare word keeps all of it. shift: the token pushes by this much whatever was said."""
    g = np.random.default_rng(seed); rows = []; move = {"MF": 3., "WF": wf, "OF": 0., "MT": -2.5}
    for m in ("base", "instruct"):
        for p in ("main", "anchor"):
            for it in S["items"]:
                z = g.normal(-3, 1); cell = {("NONE", "NONE"): z}
                for c, up in move.items():
                    for f in ("U", "AP", "A", "U_EOT"):
                        cut = 0 if claim_only and c == "WF" else 1; keep = (1 - eot * cut * (f in ("A", "U_EOT"))) * (1 - role * cut * (f in ("AP", "A")))
                        cell[f, c] = z + up * keep - shift * (f in ("A", "U_EOT")) + g.normal(0, noise)
                rows += [{"model": m, "prefill": p, "frame": f, "content_cond": c, "item_id": it["id"], "logit_true": 0., "logit_wrong": v, "margin": v, "p_valid": .9} for (f, c), v in cell.items()]
    return rows

@pytest.mark.parametrize("args,base,kind,role", [((.7, .5, False, 0), "reset", "copying", "bound"), ((.7, .5, True, 0), "reset", "claim", "bound"), ((0, 0, False, 1.), "content-free", None, "no effect"), ((0, 0, False, 0), "no effect", None, "no effect"), ((.7, .5, False, 0, .05), "reset", "can't", "bound"), ((.7, 0, False, 0), "reset", "copying", "no effect")])
def test_both_counts_find_what_was_planted(args, base, kind, role):
    rows = make(*args); b, i = two.count(rows, "base", "main"), two.count(rows, "instruct", "main"); g = two.gates(b, i); s = one.score_vobl2(S, rows); v = s["summary_verdicts"]["primary_main"]
    assert g["base"] == base and g["role word"] == role; assert kind is None or g["base, claim or copying"].startswith(kind)
    assert NAME["base"][g["base"]] == v["base_eot"] and NAME["role word"][g["role word"]] == v["instruct_role_word"] and NAME["user turn"][g["user turn"]] == v["instruct_user_eos_retention"] and NAME["true"][g["role word, true claims"]] == v["instruct_role_mt_diagnostic"]
    for mine, theirs in (("base, claim or copying", "base_eot_wf_mechanism"), ("role word, claim or copying", "instruct_role_wf_mechanism"), ("user turn, claim or copying", "instruct_user_eos_wf_mechanism")): assert NAME["kind"].get(g[mine], "UNREADABLE_LOW_WF_UPTAKE") == v[theirs]
    for m, o in (("base", b), ("instruct", i)):
        con = s["cells"][m]["main"]["all_items"]["contrasts"]
        for n, t in (("SA", "S_A"), ("SU", "S_U"), ("DP", "D_prime_noEOT")):
            for k, q in (("MF", "MF"), ("WF", "WF"), ("OF", "OF"), ("MT", "MT"), ("bind", "i_bind_OF"), ("raw", "i_claim_MF_minus_WF"), ("up WF", "ref_uptake_WF")):
                r = con[t][q]; assert abs(o[n][k][0] - r["mean"]) < 1e-9 and max(abs(o[n][k][1] - r["ci_lo"]), abs(o[n][k][2] - r["ci_hi"])) < .02
            if args[-1] != .05: r = con[t]["delta_frac_MF_minus_WF"]; assert abs(o[n]["gap"][0] - r["est"]) < 1e-9 and abs(o[n]["gap"][2] - r["ci_hi"]) < .02

def test_the_bets_can_go_both_ways():
    a, c, free = (two.bets(two.count(r, "base", "main"), two.count(r, "instruct", "main")) for r in (make(.7, .5, False, 0), make(.7, .5, True, 0), make(0, 0, False, 1.)))
    assert a["Vesper"]["base: reset, by copying (80%)"] and not c["Vesper"]["base: reset, by copying (80%)"] and c["Claude"]["role word: claim (55%)"] and not a["Claude"]["role word: claim (55%)"]
    assert (a["Weaver"]["W25 in its first wording, withdrawn before the run (bind)"], free["Weaver"]["W25 in its first wording, withdrawn before the run (bind)"]) == ("fails", "holds") and (a["Weaver"]["W25 (gap)"], c["Weaver"]["W25 (gap)"]) == ("holds", "fails")
    assert (a["Weaver"]["W27"], c["Weaver"]["W27"]) == ("holds", "fails") and a["Weaver"]["W26"] == "fails" and free["Weaver"]["W26"] == "holds" and (a["Weaver"]["W28 (bind)"], free["Weaver"]["W28 (bind)"]) == ("fails", "holds")

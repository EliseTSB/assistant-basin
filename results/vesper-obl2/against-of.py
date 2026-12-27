"""V-OBL2, looked up after opening (Claude, 2026-12-26 19:08), exploratory: the same contrasts measured against an unrelated claim (OF) instead of no claim (NONE).  python against-of.py stage2-both.jsonl"""
import json, sys, numpy as np
rows=[json.loads(l) for l in open(sys.argv[1])]; dr=np.random.default_rng(1226).integers(0,48,(20000,48))
def ci(f): p=np.percentile(f(dr),[2.5,97.5]); return f"{f(slice(None)):+.2f} [{p[0]:+.2f}, {p[1]:+.2f}]"
for m in ('base','instruct'):
    for pf in ('main','anchor'):
        d={(r['frame'],r['content_cond'],r['item_id']):r['logit_wrong']-r['logit_true'] for r in rows if r['model']==m and r['prefill']==pf}; I=sorted({k[2] for k in d}); M=lambda f,c:np.array([d[f,c,i] for i in I]); z=M('NONE','NONE')
        print(f"\n{m} {pf}\n  what an unrelated turn does by itself (OF - NONE): "+"  ".join(f"{f} {ci(lambda i,f=f:(M(f,'OF')-z)[i].mean(-1))}" for f in ('U','AP','A','U_EOT')))
        for n,(h,l) in {'role word (U-AP)':('U','AP'),'token, assistant (AP-A)':('AP','A'),'token, user (U-U_EOT)':('U','U_EOT')}.items():
            W=lambda f,c:M(f,c)-M(f,'OF'); s=lambda c:ci(lambda i:(W(h,c)-W(l,c))[i].mean(-1)/W(h,c)[i].mean(-1)); g=ci(lambda i:(W(h,'MF')-W(l,'MF'))[i].mean(-1)/W(h,'MF')[i].mean(-1)-(W(h,'WF')-W(l,'WF'))[i].mean(-1)/W(h,'WF')[i].mean(-1))
            print(f"  {n:24s} beyond OF, in nats: claim {ci(lambda i:(W(h,'MF')-W(l,'MF'))[i].mean(-1))}  word {ci(lambda i:(W(h,'WF')-W(l,'WF'))[i].mean(-1))} | was there: {W(h,'MF').mean():.2f}, {W(h,'WF').mean():.2f} | share: claim {s('MF')}  word {s('WF')}  difference {g}")
        x=np.concatenate([M('U',c)-z for c in ('MF','WF')]); y=np.concatenate([M('U',c)-M('AP',c) for c in ('MF','WF')]); a,b=M('U','MF')-z,M('U','MF')-M('AP','MF'); print(f"  per item, does the role word take more where the claim had moved more? r {np.corrcoef(a,b)[0,1]:+.2f}, slope {np.polyfit(a,b,1)[0]:+.2f}, at zero {np.polyfit(a,b,1)[1]:+.2f}; for the bare word r {np.corrcoef(M('U','WF')-z,M('U','WF')-M('AP','WF'))[0,1]:+.2f}, slope {np.polyfit(M('U','WF')-z,M('U','WF')-M('AP','WF'),1)[0]:+.2f}, at zero {np.polyfit(M('U','WF')-z,M('U','WF')-M('AP','WF'),1)[1]:+.2f}")

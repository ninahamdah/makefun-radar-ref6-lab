"""REF6 verification (Yuri, independent re-run): gate-anchored excess blend.

Reuses ref6.py definitions (same exec trick as ref6_nested.py). Computes the
one comparison the lane-4 log does NOT contain: the excess-cum blend on the
LOCKED GATE base H50-LITERAL (54), fixed-w and nested-w, plus a recompute
of the headline blend vs H50-true as a sanity cross-check.
"""
import sys, math, time
sys.path.insert(0, '/home/hatch/workspace/makefun/radar-work/lab-lane4/ref6')
src = open('/home/hatch/workspace/makefun/radar-work/lab-lane4/ref6/ref6.py').read()
cut = src.index('# ================================================================ RUN')
g = {'__name__': 'ref6_verify_gate'}
exec(compile(src[:cut], 'ref6_defs', 'exec'), g)
DS = g['DS']; BO = g['BO']; DEAD = g['DEAD']; CASES = g['CASES']
score = g['score']; picks_from_smap = g['picks_from_smap']; blend_smap = g['blend_smap']
h50_smap = g['h50_smap']; h50lit_smap = g['h50lit_smap']; exc_smap = g['exc_smap']
pct_rank = g['pct_rank']; summarize = g['summarize']; proxy_points = g['proxy_points']
log = g['log']
T0 = time.time()

# sanity recomputes of the comparators
h50_loso = {}
for cid in BO:
    tr = [c for c in BO if c != cid]
    h50_loso[cid] = score(picks_from_smap(DS[cid]['ids'], h50_smap(cid, tr), DS[cid]['pf']),
                          DS[cid]['bo'])
for c in DEAD:
    h50_loso[c] = 1.0
log('SANITY H50-true LOSO-9: mean=%.4f proxy=%d' % (
    sum(h50_loso[c] for c in CASES) / 12, proxy_points(h50_loso)))
h50lit_loso = {}
for cid in BO:
    tr = [c for c in BO if c != cid]
    h50lit_loso[cid] = score(picks_from_smap(DS[cid]['ids'], h50lit_smap(cid, tr), DS[cid]['pf']),
                             DS[cid]['bo'])
for c in DEAD:
    h50lit_loso[c] = 1.0
log('SANITY H50-LITERAL LOSO-9: mean=%.4f proxy=%d' % (
    sum(h50lit_loso[c] for c in CASES) / 12, proxy_points(h50lit_loso)))

# headline blend recompute (vs H50-true, d2 exc_cum w=0.2)
per = {}
for cid in BO:
    tr = [c for c in BO if c != cid]
    mm = exc_smap(cid, tr, 0, 'd2')
    hm = h50_smap(cid, tr)
    per[cid] = score(picks_from_smap(DS[cid]['ids'], blend_smap(mm, hm, 0.2), DS[cid]['pf']),
                     DS[cid]['bo'])
for c in DEAD:
    per[c] = 1.0
summarize('VERIFY blend excess-d2 exc_cum w=0.2 vs H50-true LOSO-9', per, register=False)

# gate-anchored: same blend on the H50-LITERAL base, fixed w
for w in (0.1, 0.2, 0.3):
    per = {}
    for cid in BO:
        tr = [c for c in BO if c != cid]
        mm = exc_smap(cid, tr, 0, 'd2')
        hm = h50lit_smap(cid, tr)
        per[cid] = score(picks_from_smap(DS[cid]['ids'], blend_smap(mm, hm, w), DS[cid]['pf']),
                         DS[cid]['bo'])
    for c in DEAD:
        per[c] = 1.0
    summarize('VERIFY blend excess-d2 exc_cum w=%.1f vs H50-LITERAL LOSO-9' % w, per,
              register=False)

# gate-anchored nested w (inner LOSO on the 8 training cases)
WGRID = (0.0, 0.1, 0.2, 0.3)
per_n, picks_n = {}, {}
for cid in BO:
    tr = [c for c in BO if c != cid]
    best_w, best_m = None, -1
    for w in WGRID:
        tot = 0.0
        for ic in tr:
            itr = [c for c in tr if c != ic]
            mm = exc_smap(ic, itr, 0, 'd2')
            hm = h50lit_smap(ic, itr)
            tot += score(picks_from_smap(DS[ic]['ids'], blend_smap(mm, hm, w), DS[ic]['pf']),
                         DS[ic]['bo'])
        tot /= len(tr)
        if tot > best_m + 1e-12:
            best_m, best_w = tot, w
    picks_n[cid] = (best_w, round(best_m, 4))
    mm = exc_smap(cid, tr, 0, 'd2')
    hm = h50lit_smap(cid, tr)
    per_n[cid] = score(picks_from_smap(DS[cid]['ids'], blend_smap(mm, hm, best_w), DS[cid]['pf']),
                       DS[cid]['bo'])
for c in DEAD:
    per_n[c] = 1.0
log('VERIFY nested w picks (vs H50-LITERAL, d2 exc_cum): %s' % picks_n)
summarize('VERIFY blend excess-d2 exc_cum NESTED-w vs H50-LITERAL LOSO-9', per_n,
          nested_proxy=proxy_points(per_n), register=False)

# paired diffs: gate-anchored blend w=0.2 minus H50-literal
blend02lit = {}
for cid in BO:
    tr = [c for c in BO if c != cid]
    mm = exc_smap(cid, tr, 0, 'd2')
    hm = h50lit_smap(cid, tr)
    blend02lit[cid] = score(picks_from_smap(DS[cid]['ids'], blend_smap(mm, hm, 0.2), DS[cid]['pf']),
                            DS[cid]['bo'])
for c in DEAD:
    blend02lit[c] = 1.0
diffs = {c: round(blend02lit[c] - h50lit_loso[c], 4) for c in BO}
log('VERIFY paired diffs blend-w0.2-d2 MINUS H50-LITERAL: %s' % diffs)
nz = [d for d in diffs.values() if abs(d) > 1e-9]
npos = sum(1 for d in nz if d > 0)
log('VERIFY non-zero diffs: %d, positive: %d, negative: %d, mean diff=%.4f' % (
    len(nz), npos, len(nz) - npos, sum(nz) / len(nz) if nz else 0.0))
log('')
log('TOTAL wall %.1fs' % (time.time() - T0))
log('DONE')

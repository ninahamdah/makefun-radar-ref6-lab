"""REF6 follow-up: nested validation of the excess-cum blend lead.

The fixed-w blend 0.2*pct(exc_cum) + 0.8*pct(H50-true) scored LOSO proxy
64 (mean 0.6009, no regressions) in ref6.py — but w was a fixed grid, not
nested-selected. This script prices in the selection honestly:
  1. nested w in {0, 0.1, 0.2, 0.3} for the excess-cum blend (d2 gate
     definition; d1 as sensitivity), inner LOSO on the 8 training cases;
  2. fixed w=0.3 shape check + exc_cum_mean blend (sum-vs-mean definition);
  3. nested w for the exc_z blend (expected: w=0);
  4. paired per-case differences blend-vs-H50-true + sign test;
  5. pick-change table: which picks move, and are the new picks breakouts?
"""
import sys, math, time
sys.path.insert(0, '/home/hatch/workspace/makefun/radar-work/lab-lane4/ref6')
import numpy as np
src = open('/home/hatch/workspace/makefun/radar-work/lab-lane4/ref6/ref6.py').read()
cut = src.index('# ================================================================ RUN')
g = {'__name__': 'ref6_nested'}
exec(compile(src[:cut], 'ref6_defs', 'exec'), g)
DS = g['DS']; BO = g['BO']; DEAD = g['DEAD']; CASES = g['CASES']; V23 = g['V23']
score = g['score']; picks_from_smap = g['picks_from_smap']; blend_smap = g['blend_smap']
h50_smap = g['h50_smap']; exc_smap = g['exc_smap']; pct_rank = g['pct_rank']
summarize = g['summarize']; proxy_points = g['proxy_points']; bar_profile = g['bar_profile']
log = g['log']
T0 = time.time()

# H50-true LOSO (recomputed here for the paired table)
h50_loso = {}
for cid in BO:
    tr = [c for c in BO if c != cid]
    h50_loso[cid] = score(picks_from_smap(DS[cid]['ids'], h50_smap(cid, tr), DS[cid]['pf']),
                          DS[cid]['bo'])
for c in DEAD:
    h50_loso[c] = 1.0
log('H50-true LOSO-9 (recomputed): mean=%.4f proxy=%d' % (
    sum(h50_loso[c] for c in CASES) / 12, proxy_points(h50_loso)))

WGRID = (0.0, 0.1, 0.2, 0.3)

def nested_blend(feat_idx, mode, base='h50true'):
    """Nested w for w*pct(excess feat) + (1-w)*pct(H50-true).
    Inner LOSO on the 8 training cases (B refit at 4000 iters inside the
    inner loop for speed; outer evaluation uses full 6000-iter B)."""
    per, picks = {}, {}
    for cid in BO:
        tr = [c for c in BO if c != cid]
        best_w, best_m = None, -1
        for w in WGRID:
            tot = 0.0
            for ic in tr:
                itr = [c for c in tr if c != ic]
                mm = exc_smap(ic, itr, feat_idx, mode)
                hm = h50_smap(ic, itr, iters=4000)
                tot += score(picks_from_smap(DS[ic]['ids'], blend_smap(mm, hm, w), DS[ic]['pf']),
                             DS[ic]['bo'])
            tot /= len(tr)
            if tot > best_m + 1e-12:
                best_m, best_w = tot, w
        picks[cid] = (best_w, round(best_m, 4))
        mm = exc_smap(cid, tr, feat_idx, mode)
        hm = h50_smap(cid, tr)
        per[cid] = score(picks_from_smap(DS[cid]['ids'], blend_smap(mm, hm, best_w), DS[cid]['pf']),
                         DS[cid]['bo'])
    for c in DEAD:
        per[c] = 1.0
    return per, picks

for feat_idx, name in ((0, 'exc_cum'), (2, 'exc_z')):
    for mode in ('d2', 'd1'):
        per, picks = nested_blend(feat_idx, mode)
        log('nested w picks (%s %s): %s' % (mode, name, picks))
        summarize('blend excess-%s %s NESTED-w LOSO-9' % (mode, name), per,
                  nested_proxy=proxy_points(per))

# fixed w=0.3 shape check + exc_cum_mean blend, d2 (gate definition)
for feat_idx, name in ((0, 'exc_cum'), (3, 'exc_cum_mean')):
    for w in (0.3,):
        per = {}
        for cid in BO:
            tr = [c for c in BO if c != cid]
            mm = exc_smap(cid, tr, feat_idx, 'd2')
            hm = h50_smap(cid, tr)
            per[cid] = score(picks_from_smap(DS[cid]['ids'], blend_smap(mm, hm, w), DS[cid]['pf']),
                             DS[cid]['bo'])
        for c in DEAD:
            per[c] = 1.0
        summarize('blend excess-d2 %s w=%.1f LOSO-9' % (name, w), per)
for w in (0.1, 0.2):
    per = {}
    for cid in BO:
        tr = [c for c in BO if c != cid]
        mm = exc_smap(cid, tr, 3, 'd2')
        hm = h50_smap(cid, tr)
        per[cid] = score(picks_from_smap(DS[cid]['ids'], blend_smap(mm, hm, w), DS[cid]['pf']),
                         DS[cid]['bo'])
    for c in DEAD:
        per[c] = 1.0
    summarize('blend excess-d2 exc_cum_mean w=%.1f LOSO-9' % w, per)

# paired differences: blend exc_cum w=0.2 d2 vs H50-true
blend02 = {}
for cid in BO:
    tr = [c for c in BO if c != cid]
    mm = exc_smap(cid, tr, 0, 'd2')
    hm = h50_smap(cid, tr)
    blend02[cid] = score(picks_from_smap(DS[cid]['ids'], blend_smap(mm, hm, 0.2), DS[cid]['pf']),
                         DS[cid]['bo'])
for c in DEAD:
    blend02[c] = 1.0
diffs = {c: round(blend02[c] - h50_loso[c], 4) for c in BO}
log('paired diffs blend-exc_cum-w0.2-d2 MINUS H50-true: %s' % diffs)
nz = [d for d in diffs.values() if abs(d) > 1e-9]
npos = sum(1 for d in nz if d > 0)
log('non-zero diffs: %d, positive: %d, negative: %d, mean diff=%.4f' % (
    len(nz), npos, len(nz) - npos, sum(nz) / len(nz) if nz else 0.0))
log('sign-test p (two-sided, %d/%d positive, null p=0.5): %.4f' % (
    npos, len(nz), 2 * (0.5 ** len(nz)) * sum(math.comb(len(nz), k) for k in range(npos, len(nz) + 1)) if nz else 1.0))
import statistics
if len(nz) >= 2:
    md = statistics.mean(nz)
    sd = statistics.stdev(nz)
    t = md / (sd / math.sqrt(len(nz))) if sd > 0 else float('inf')
    log('paired t = %.2f (mean diff %.4f, sd %.4f, n=%d)' % (t, md, sd, len(nz)))

# pick-change table
log('--- pick changes: H50-true vs blend exc_cum w=0.2 d2 (LOSO) ---')
for cid in BO:
    tr = [c for c in BO if c != cid]
    hm = h50_smap(cid, tr)
    mm = exc_smap(cid, tr, 0, 'd2')
    pk_h = picks_from_smap(DS[cid]['ids'], hm, DS[cid]['pf'])
    pk_b = picks_from_smap(DS[cid]['ids'], blend_smap(mm, hm, 0.2), DS[cid]['pf'])
    boset = set(DS[cid]['bo'])
    added = [i for i in pk_b if i not in pk_h]
    dropped = [i for i in pk_h if i not in pk_b]
    def fmt(ids):
        return ', '.join('%s%s' % (i, '*' if i in boset else '') for i in ids) if ids else '-'
    log('  %s H50=%.4f blend=%.4f | added: %s | dropped: %s' % (
        cid, h50_loso[cid], blend02[cid], fmt(added), fmt(dropped)))
log('')
log('TOTAL wall %.1fs' % (time.time() - T0))
log('DONE')

"""Lane 4 — REFERENSI #6 harvest (Muse, Tincan diskusi-bounty seq 6096-6105;
full text 6098-6105; Yuko's approved order seq 6107 §1).

Mechanisms, all fittable + stdlib(numpy) + deterministic:
  (c) STABILITY SELECTION (Meinshausen-Buehlmann 2010) — FIRST, with (b).
      Base selector = L1-penalised logistic (team's logistic family, fixed
      lambda grid {0.005, 0.01, 0.02}); B=50 seeded half-subsamples of the
      pooled eligible training games; pi_thr in {0.6, 0.7, 0.8, 0.9}.
      Stability is computed on TRAINING folds only. Full table reported,
      not just the kept set. Also run through the same table: the 43 rich
      features (C4 family) and the Brief-#5 mechanism features
      (PINTO/Bass/Kleinberg/STEP).
  (b) SHRINKAGE EMPIRICAL-BAYES (James-Stein / partial pooling) — FIRST.
      (b-i) per-regime logistic coefficients shrunk to pooled values,
            B per coefficient by DerSimonian-Laird, with Efron
            limited-translation guard (pull capped at 2 SE of the raw
            regime estimate); (b-ii) 21 logistic weights shrunk to 0 with
            lambda chosen by marginal likelihood (type-II MLE, Laplace)
            INSIDE the training fold; (b-iii) per-fold LOSO estimates
            themselves shrunk when comparing candidates (reporting
            adjustment, not a ranker).
  (a) RANKING UPSIDE / UCB — SECOND (upside bet). OLS log-multiplier on
      the same 21 features; pooled residual SD sigma; score =
      mean + k * sigma * sqrt(1 + leverage) — the standard upper
      prediction bound. HONEST NOTE: a single pooled sigma with NO
      per-game term cannot change any ranking (constant shift), so the
      operative per-game term is the leverage sqrt(1+h_i); true quantile
      regression needs an LP solver, NOT stdlib. k chosen ONLY in inner
      fold / nested CV; k=0 ranking always reported alongside.
      Percentile-80 proxy = mean + 0.84*sigma*sqrt(1+h). Per-regime
      sigma sensitivity run as the brief's noise check.
  (d) EXCESS GROWTH RELATIVE TO PLATFORM — SECOND (upside bet). Per-day
      excess = game daily growth - platform drift that day; drift =
      median ratio of established games (visits >= 25000, plentiful:
      90-125/case). Features: 14-day cumulative excess; last-3-day
      excess; excess z-score using cross-sectional SD of established
      games. TWO drift definitions, labelled: (d1) in-snapshot drift
      (test snapshot's own established games' daily visits — inputs,
      same standing as the team's own g3/g77 platform features);
      (d2) training-only drift reference (median over training cases
      by day index) — the strict reading of Yuko's gate. The verdict
      uses (d2); (d1) is a sensitivity.

PROTOCOL (Yuko seq 6097 §3 + 6107 §1, MUST obey): canonical dead-excluded
9-fold LOSO (train stack = other 8 breakout cases only, dead weeks NEVER
in training; dead cases score 1.0 via the fixed dead-week gate only);
sigma/k UCB, shrinkage hyperparameters, stability scheme+seed+threshold,
and excess-growth definitions all locked or chosen in inner fold before
evaluation; label fit / strict-LOSO / nested separately; no regression vs
v23 per case (fit AND LOSO); viral/none must not regress materially;
raw+sha for Yuko's re-run before any rising claim.

Comparators (gate numbers): v23 = 52, C4 = 54, H50-literal = 54
(gate-locked); H50-true variant = 58 (component variant, labelled as
such, never as the gate). H85 (88 claim, parallel lane) is NOT this task.

Fixed team rules: dead gate (g3<1.08 AND g77<0.07 -> empty list),
list lengths 6/9/10 by platform g3 (H50 lengths), eligible pool
visits < 25,000. H50 = 0.5*pct(B logistic 21 feats, l2=1 cw=5 6000 iters)
+ 0.5*pct(v23_true, faded-spike sentinel -1.0).

Variant counting: EVERY LOSO-evaluated design is appended to VARIANTS
with its fit/LOSO/nested numbers; the count is reported at the end.
"""
import sys, math, json, time
sys.path.insert(0, '/home/hatch/workspace/makefun/radar-work/lab-better')
sys.path.insert(0, '/home/hatch/workspace/makefun/radar-work/lab-85')
sys.path.insert(0, '/home/hatch/workspace/makefun/radar-work/lab-lane4/ref6')
import numpy as np
from common import load_all, score, proxy_points, bar_profile, CASES, KIND, median
from features2 import game_features2, FEAT2, v23_scores as _v23_replica
from v23_true import v23_true_scores
from search2 import train_logistic_w
from feats85 import rich_features, FEAT85

T0 = time.time()
SEED = 20261206
V23 = {'p01': 0.1078, 'p02': 0.0, 'p03': 0.4539, 'p04': 0.2108, 'p05': 0.2574,
       'p06': 0.3152, 'p07': 0.4427, 'p08': 0.6333, 'p09': 0.5520,
       'p10': 1.0, 'p11': 1.0, 'p12': 1.0}
BO = ['p01', 'p02', 'p03', 'p04', 'p05', 'p06', 'p07', 'p08', 'p09']
DEAD = ['p10', 'p11', 'p12']
KIT = '/home/hatch/workspace/makefun/radar-work/kit-new'
VARIANTS = []  # (name, fit_proxy, loso_proxy, nested_proxy, loso_mean, bars, worst_regr)

def log(*a):
    print(*a, flush=True)

def pct_rank(vals):
    v = np.asarray(vals, float)
    n = len(v)
    if n <= 1:
        return np.full(n, 0.5)
    order = np.argsort(v, kind='stable')
    r = np.empty(n)
    r[order] = np.arange(n) / (n - 1)
    return r

def k_for(pf, lengths=(6, 9, 10)):
    g3 = pf['g3']
    return lengths[0] if g3 < 1.28 else (lengths[1] if g3 < 1.48 else lengths[2])

def dead_gate(pf):
    return pf['g3'] < 1.08 and pf['g77'] < 0.07

def picks_from_smap(ids, smap, pf, lengths=(6, 9, 10)):
    if dead_gate(pf):
        return []
    order = sorted(ids, key=lambda i: (-smap[i], i))
    return order[:k_for(pf, lengths)]

def regime_str(per):
    def pr(kind, bar):
        cs = [c for c in CASES if KIND[c] == kind]
        return sum(1 for c in cs if per[c] >= bar) / len(cs)
    q = 12 * sum(pr('quiet', b) for b in (0.2, 0.4, 0.6))
    n = 6 * sum(pr('normal', b) for b in (0.2, 0.4, 0.6))
    v = 12 * sum(pr('viral', b) for b in (0.2, 0.4, 0.6))
    d = 10.0 * sum(1 for c in DEAD if per[c] >= 1.0) / len(DEAD)
    return '%d/%d/%d/%d' % (q, n, v, d)

def summarize(name, per, extra='', register=True, fit_proxy=None, nested_proxy=None):
    mean12 = sum(per[c] for c in CASES) / 12
    log('%-38s mean=%.4f proxy=%d bars=%s q/n/v/d=%s %s' % (
        name, mean12, proxy_points(per), bar_profile(per),
        regime_str(per), extra))
    log('     per-case:', {c: round(per[c], 4) for c in CASES})
    regr = {c: round(per[c] - V23[c], 4) for c in CASES if per[c] < V23[c] - 1e-9}
    if regr:
        log('     REGRESSIONS vs v23:', regr)
    else:
        log('     regressions vs v23: none')
    if register:
        VARIANTS.append((name, fit_proxy, proxy_points(per), nested_proxy,
                         round(mean12, 4), str(bar_profile(per)),
                         min([round(per[c] - V23[c], 4) for c in BO]) if regr else 0.0))
    return per

def loso_smap(score_fn):
    """score_fn(cid, train_cases) -> id->score map. Strict LOSO-9."""
    per = {}
    for cid in BO:
        tr = [c for c in BO if c != cid]
        per[cid] = score(picks_from_smap(DS[cid]['ids'], score_fn(cid, tr), DS[cid]['pf']),
                         DS[cid]['bo'])
    for c in DEAD:
        per[c] = 1.0
    return per

def eval_smap(smap_fn, lengths=(6, 9, 10)):
    per = {}
    for cid in CASES:
        per[cid] = score(picks_from_smap(DS[cid]['ids'], smap_fn(cid), DS[cid]['pf'], lengths),
                         DS[cid]['bo'])
    return per

def auc(labels, vals):
    pos = [v for l, v in zip(labels, vals) if l == 1]
    neg = [v for l, v in zip(labels, vals) if l == 0]
    if not pos or not neg:
        return float('nan')
    s = sorted(pos + neg)
    rank = {}
    i = 0
    while i < len(s):
        k = i
        while k + 1 < len(s) and s[k + 1] == s[i]:
            k += 1
        rank[s[i]] = 0.5 * (i + k) + 1
        i = k + 1
    rp = sum(rank[v] for v in pos)
    n1, n0 = len(pos), len(neg)
    return (rp - n1 * (n1 + 1) / 2) / (n1 * n0)

def kind_of(pf):
    g3 = pf['g3']
    return 'quiet' if g3 < 1.28 else ('normal' if g3 < 1.48 else 'viral')

# ================================================================ data
data = load_all()
ex1_in = json.load(open(f'{KIT}/examples/input/ex1.in'))

# --- Brief-#5 mechanism features (copied compactly from ref5.py; read-only ref) ---
P_GRID = np.array([0.005, 0.01, 0.02, 0.04, 0.08, 0.16])
Q_GRID = np.array([0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6])

def _bass_G(p, q, t):
    s = p + q
    return (1 - np.exp(-s * t)) / (1 + (q / p) * np.exp(-s * t))

def fit_bass(dv):
    dv = np.asarray(dv, float)
    n = len(dv)
    C = np.cumsum(dv)
    tot = C[-1]
    if tot <= 0:
        return dict(p=0.01, q=0.1, m=0.0, tstar=99.0, proj30=0.0, tot=0.0)
    t = np.arange(1, n + 1, dtype=float)
    best = None
    for _p in P_GRID:
        for _q in Q_GRID:
            G = _bass_G(_p, _q, t)
            m = float(C @ G / (G @ G))
            if m < tot:
                m = tot
            sse = float(np.sum((C - m * G) ** 2))
            if best is None or sse < best[0]:
                best = (sse, _p, _q, m)
    sse, p, q, m = best
    tstar = math.log(q / p) / (p + q) if q > p else 0.0
    proj30 = m * (_bass_G(p, q, np.array([float(n + 30)]))[0] - _bass_G(p, q, t)[-1])
    return dict(p=p, q=q, m=m, tstar=tstar, proj30=max(proj30, 0.0), tot=tot)

def kleinberg_features(dv, gamma=2.0, max_state=3):
    dv = [float(x) for x in dv]
    lam0 = max(sum(dv[:7]) / 7.0, 0.5)
    lam = [lam0 * (2.0 ** s) for s in range(max_state + 1)]
    n = len(dv)
    S = max_state + 1
    ll = [[dv[t] * math.log(lam[s]) - lam[s] for s in range(S)] for t in range(n)]
    NEG = -1e18
    dp = [ll[0][s] for s in range(S)]
    back = []
    for t in range(1, n):
        ndp = [NEG] * S
        nb = [0] * S
        for s in range(S):
            best, bj = NEG, 0
            for prev in range(S):
                cost = gamma * (s - prev) if s > prev else 0.0
                v = dp[prev] - cost
                if v > best:
                    best, bj = v, prev
            ndp[s] = best + ll[t][s]
            nb[s] = bj
        dp = ndp
        back.append(nb)
    s = max(range(S), key=lambda i: dp[i])
    seq = [0] * n
    seq[-1] = s
    for t in range(n - 1, 0, -1):
        s = back[t - 1][s]
        seq[t - 1] = s
    end = seq[-1]
    rising = 1.0 if end > seq[-4] else 0.0
    if end >= 1:
        start = n - 1
        while start > 0 and seq[start - 1] >= 1:
            start -= 1
        onset = (n - 1) - start
    else:
        onset = float(n)
    return dict(end=float(end), onset=float(onset), rising=rising,
                score=2.0 * end + 1.0 * rising - 0.1 * onset)

def step_features(dv):
    dv = [float(x) for x in dv]
    best = None
    for s in range(3, max(4, len(dv) - 2)):
        pre, post = dv[:s], dv[s:]
        pm = sum(pre) / len(pre)
        qm = sum(post) / len(post)
        ratio = (qm / pm) if pm > 0 else (float('inf') if qm > 0 else 1.0)
        if best is None or ratio > best[0]:
            best = (ratio, s, pm, qm)
    ratio, s, pm, qm = best
    post = dv[s:]
    persist = sum(1 for x in post if x >= pm) / len(post) if pm > 0 else 0.0
    return dict(ratio=ratio, step_day=s, since=float(len(dv) - 1 - s), persist=persist,
                post_level=qm, pre_mean=pm,
                score_a=math.log(min(ratio, 50.0)),
                score_b=math.log1p(qm) + math.log(min(ratio, 50.0)))

def pinto_design(games):
    X, y = [], []
    for g in games:
        if g['visits'] >= 25000:
            continue
        X.append([math.log1p(x) for x in g['daily_visits']])
        y.append(math.log1p(g['_out']))
    return np.array(X, float), np.array(y, float)

def fit_pinto(train_cases, lam_r, lam_s):
    X = np.vstack([DS[c]['Xp'] for c in train_cases])
    y = np.concatenate([DS[c]['yp'] for c in train_cases])
    n, d = X.shape
    Xd = np.hstack([X, np.ones((n, 1))])
    D = np.zeros((d - 2, d + 1))
    for i in range(d - 2):
        D[i, i] = 1.0; D[i, i + 1] = -2.0; D[i, i + 2] = 1.0
    P = lam_r * np.eye(d + 1)
    P[-1, -1] = 0.0
    P = P + lam_s * (D.T @ D)
    A = Xd.T @ Xd + P
    return np.linalg.solve(A, Xd.T @ y)

def pinto_pred(w, cid):
    Xd = np.hstack([DS[cid]['Xp'], np.ones((len(DS[cid]['Xp']), 1))])
    return Xd @ w

# --- (d) excess growth: drift from ESTABLISHED games (visits >= 25000) ---
def drift_series(games):
    """Per-day t=1..13: median ratio + cross-sectional SD over established
    games in THIS snapshot. Returns (drift[13], sd[13]). Ratios use
    dv[t]/max(dv[t-1],1); a transition counts only if dv[t-1] > 0."""
    est = [g for g in games if g['visits'] >= 25000]
    drift, sd = [], []
    for t in range(1, 14):
        rs = [g['daily_visits'][t] / g['daily_visits'][t - 1]
              for g in est if g['daily_visits'][t - 1] > 0]
        drift.append(float(np.median(rs)) if rs else 1.0)
        sd.append(float(np.std(rs)) if len(rs) > 1 else 0.5)
    return np.array(drift), np.array(sd)

def excess_feats(g, drift, sd):
    """(exc_cum, exc_l3, exc_z, exc_cum_mean, exc_l3_mean).
    Transitions with dv[t-1]==0 are skipped (new-track games)."""
    dv = g['daily_visits']
    e_all, e_l3 = [], []
    for t in range(1, 14):
        if dv[t - 1] <= 0:
            continue
        e = dv[t] / dv[t - 1] - drift[t - 1]
        e_all.append(e)
        if t >= 11:
            e_l3.append(e)
    n3 = len(e_l3)
    sd_l3 = float(np.mean(sd[10:13])) if len(sd) >= 13 else 0.5
    exc_l3 = float(np.sum(e_l3))
    exc_z = exc_l3 / max(sd_l3 * math.sqrt(max(n3, 1)), 1e-9)
    return (float(np.sum(e_all)), exc_l3, exc_z,
            float(np.mean(e_all)) if e_all else 0.0,
            float(np.mean(e_l3)) if e_l3 else 0.0)

DS = {}
for cid in CASES:
    d = data[cid]
    games = [g for g in d['games'] if g['visits'] < 25000]
    ids = [g['id'] for g in games]
    X21 = np.array([[game_features2(g)[k] for k in FEAT2] for g in games], float)
    rf = rich_features(d['games'], d['pf'])
    X43 = np.array([[rf[i][k] for k in FEAT85] for i in ids], float)
    y = np.array([1.0 if g['_bo'] else 0.0 for g in games])
    ym = np.array([math.log(max(g['_out'], 1) / max(g['visits'], 1)) for g in games], float)
    Xp, yp = pinto_design(d['games'])
    bass = [fit_bass(g['daily_visits']) for g in games]
    klein = [kleinberg_features(g['daily_visits'], 2.0) for g in games]
    step = [step_features(g['daily_visits']) for g in games]
    drift, sd = drift_series(d['games'])
    exc = np.array([excess_feats(g, drift, sd) for g in games], float)  # d1, in-snapshot
    DS[cid] = dict(ids=ids, games=games, X21=X21, X43=X43, y=y, ym=ym, pf=d['pf'],
                   bo=d['breakouts'], Xp=Xp, yp=yp, bass=bass, klein=klein, step=step,
                   drift=drift, sd=sd, exc_d1=exc)
# d2 drift reference is computed per training fold (see excess section).

# ex1 (7-day window; smoke check only)
ex1_games = [g for g in ex1_in['games'] if g['visits'] < 25000]
ex1_ids = [g['id'] for g in ex1_games]
ex1_pf = {'g3': 999.0, 'g77': 999.0}
ex1_X21 = np.array([[game_features2(g)[k] for k in FEAT2] for g in ex1_games], float)
ex1_Xp = np.array([[math.log1p(x) for x in ([0] * (14 - len(g['daily_visits'])) + g['daily_visits'])]
                    for g in ex1_games], float)

# --- H50 comparators (copied from ref5.py; read-only ref) ---
_BMODEL = {}
def b_model(train_cases, iters=6000):
    key = (tuple(sorted(train_cases)), iters)
    if key not in _BMODEL:
        X = np.vstack([DS[c]['X21'] for c in train_cases])
        y = np.concatenate([DS[c]['y'] for c in train_cases])
        _BMODEL[key] = train_logistic_w(X, y, l2=1.0, cw=5.0, iters=iters, lr=0.05)
    return _BMODEL[key]

def h50_smap(cid, train_cases, iters=6000):
    d = DS[cid]
    m = b_model(train_cases, iters)
    w, b, mu, sd = m
    z = (d['X21'] - mu) / sd @ w + b
    pB = pct_rank(z)
    vs = v23_true_scores(d['games'])
    pv = pct_rank([vs.get(i, -1.0) for i in d['ids']])
    return {i: 0.5 * a + 0.5 * c for i, a, c in zip(d['ids'], pB, pv)}

V23REP = {}
for _cid in CASES:
    _vs = _v23_replica(data[_cid]['games'], data[_cid]['pf'])
    _v = np.array([_vs.get(i, -1.0) for i in DS[_cid]['ids']], float)
    V23REP[_cid] = pct_rank(_v)

def h50lit_smap(cid, train_cases):
    d = DS[cid]
    m = b_model(train_cases, iters=1500)
    w, b, mu, sd = m
    z = (d['X21'] - mu) / sd @ w + b
    pB = pct_rank(z)
    pv = V23REP[cid]
    return {i: 0.5 * a + 0.5 * c for i, a, c in zip(d['ids'], pB, pv)}

def blend_smap(m1, m2, w):
    ids = list(m1.keys())
    pm = pct_rank([m1[i] for i in ids])
    ph = pct_rank([m2[i] for i in ids])
    return {i: w * a + (1 - w) * b for i, a, b in zip(ids, pm, ph)}

# ================================================================ (c) stability selection
def _lip_const(Xs, sw):
    """Largest eigenvalue of Xs^T diag(sw) Xs / S (power iteration)."""
    S = sw.sum()
    A = (Xs * (sw / S)[:, None]).T @ Xs
    v = np.ones(Xs.shape[1])
    for _ in range(60):
        v = A @ v
        nrm = np.linalg.norm(v)
        if nrm == 0:
            return 1.0
        v = v / nrm
    return float(v @ (A @ v))

def fit_l1_logistic(X, y, mu, sd, lam, cw=5.0, iters=400):
    """Proximal-gradient L1 logistic. X raw (standardised inside with the
    fold's mu/sd, fixed). Returns w (d,) + intercept. Deterministic."""
    Xs = (X - mu) / sd
    n, d = Xs.shape
    sw = np.where(y == 1, cw, 1.0)
    S = sw.sum()
    L = 0.25 * _lip_const(Xs, sw) + 1e-9
    step = 1.0 / L
    w = np.zeros(d)
    b = 0.0
    ypm = np.where(y == 1, 1.0, -1.0)
    for _ in range(iters):
        z = np.clip(Xs @ w + b, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z))
        err = (p - y) * sw / S
        gw = Xs.T @ err
        gb = float(err.sum())
        w = np.sign(w - step * gw) * np.maximum(np.abs(w - step * gw) - step * lam, 0.0)
        b = b - step * gb
    return w, b

LAM_GRID = (0.005, 0.01, 0.02)
PI_THR = (0.6, 0.7, 0.8, 0.9)
B_SUB = 50

def stability_table(train_cases, Xkey, names, B=B_SUB, seed=SEED):
    """Meinshausen-Buehlmann stability: B seeded half-subsamples of the
    pooled eligible training games; base selector = L1 logistic at each
    lambda in LAM_GRID. Returns freq[lambda][feature] in [0,1]."""
    X = np.vstack([DS[c][Xkey] for c in train_cases])
    y = np.concatenate([DS[c]['y'] for c in train_cases])
    mu, sd = X.mean(0), X.std(0) + 1e-9
    n = len(y)
    rng = np.random.default_rng(seed)
    freq = {lam: np.zeros(len(names)) for lam in LAM_GRID}
    for _ in range(B):
        idx = rng.permutation(n)[:n // 2]
        for lam in LAM_GRID:
            w, _ = fit_l1_logistic(X[idx], y[idx], mu, sd, lam, iters=300)
            freq[lam] += (np.abs(w) > 1e-4).astype(float)
    for lam in LAM_GRID:
        freq[lam] /= B
    return freq, mu, sd

def mech_feat_matrix(cid, pinto_w=None):
    """Brief-#5 mechanism features per game (for the stability table):
    PINTO pred (needs a fit), Bass log-proj, Bass q, Bass t*, Klein end,
    Klein onset, Klein rising, Klein score, STEP ratio, STEP post-level,
    STEP persist, STEP score_a, STEP score_b. PINTO uses pinto_w if given
    (fit-on-9 diagnostic) else zeros (not used per-fold)."""
    d = DS[cid]
    if pinto_w is not None:
        pp = pinto_pred(pinto_w, cid)
    else:
        pp = np.zeros(len(d['ids']))
    cols = [
        pp,
        np.array([math.log1p(g['visits'] + b['proj30']) for g, b in zip(d['games'], d['bass'])]),
        np.array([b['q'] for b in d['bass']]),
        np.array([min(b['tstar'], 44.0) / 44.0 for b in d['bass']]),
        np.array([k['end'] for k in d['klein']]),
        np.array([k['onset'] / 14.0 for k in d['klein']]),
        np.array([k['rising'] for k in d['klein']]),
        np.array([k['score'] for k in d['klein']]),
        np.array([math.log(min(s['ratio'], 50.0)) for s in d['step']]),
        np.array([math.log1p(s['post_level']) for s in d['step']]),
        np.array([s['persist'] for s in d['step']]),
        np.array([s['score_a'] for s in d['step']]),
        np.array([s['score_b'] for s in d['step']]),
    ]
    return np.column_stack(cols)

MECH_NAMES = ['pinto_pred', 'bass_logproj', 'bass_q', 'bass_tstar', 'klein_end',
              'klein_onset', 'klein_rising', 'klein_score', 'step_logratio',
              'step_postlevel', 'step_persist', 'step_score_a', 'step_score_b']
# attach mechanism matrix to DS (PINTO pred filled later for diagnostics)
for _cid in CASES:
    DS[_cid]['XMECH0'] = mech_feat_matrix(_cid)

# ================================================================ (b) shrinkage
def train_ridge_ms(X, y, mu, sd, lam_sum, cw=5.0, iters=6000):
    """Ridge logistic, sum-scale penalty (lam_sum/2)||w||^2, explicit mu/sd.
    Team l2=1 equivalent: lam_sum = 1.0 * S/n. Returns (w, b, H, loglik)."""
    Xs = (X - mu) / sd
    n, d = Xs.shape
    sw = np.where(y == 1, cw, 1.0)
    S = sw.sum()
    # Lipschitz: 0.25*lambda_max(Xs'diag(sw)Xs) + lam_sum; _lip_const
    # returns lambda_max(Xs'diag(sw/S)Xs), hence the *S.
    Lg = 0.25 * _lip_const(Xs, sw) * S + lam_sum
    step = 1.0 / Lg
    w = np.zeros(d)
    b = 0.0
    for _ in range(iters):
        z = np.clip(Xs @ w + b, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z))
        err = (p - y) * sw
        gw = Xs.T @ err + lam_sum * w
        gb = float(err.sum())
        w = w - step * gw
        b = b - step * gb
    z = np.clip(Xs @ w + b, -30, 30)
    p = 1.0 / (1.0 + np.exp(-z))
    ll = float(np.sum(sw * (y * np.log(np.maximum(p, 1e-12)) +
                            (1 - y) * np.log(np.maximum(1 - p, 1e-12)))))
    H = (Xs * (sw * p * (1 - p))[:, None]).T @ Xs + lam_sum * np.eye(d)
    return w, b, H, ll

def laplace_logml(X, y, mu, sd, lam_sum, cw=5.0, iters=2000):
    w, b, H, ll = train_ridge_ms(X, y, mu, sd, lam_sum, cw, iters)
    d = X.shape[1]
    sign, logdet = np.linalg.slogdet(H)
    if sign <= 0:
        return -np.inf, w, b
    return ll - 0.5 * lam_sum * float(w @ w) + 0.5 * d * math.log(lam_sum) - 0.5 * logdet, w, b

LAM2_GRID = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)

def type2_lambda(train_cases, Xkey='X21'):
    """Pick lambda by Laplace marginal likelihood INSIDE the training fold."""
    X = np.vstack([DS[c][Xkey] for c in train_cases])
    y = np.concatenate([DS[c]['y'] for c in train_cases])
    mu, sd = X.mean(0), X.std(0) + 1e-9
    best, best_lam = -np.inf, None
    scores = {}
    for lam in LAM2_GRID:
        ml, _, _ = laplace_logml(X, y, mu, sd, lam, iters=2000)
        scores[lam] = round(ml, 1)
        if ml > best:
            best, best_lam = ml, lam
    return best_lam, scores, mu, sd

def regime_shrunk_weights(train_cases, guard=True):
    """(b-i): per-regime logistic weights shrunk to pooled with
    DerSimonian-Laird per-coefficient B; Efron limited-translation guard
    caps each coefficient's pull at 2 SE of the raw regime estimate.
    Returns dict regime -> (w_used, B_mean, guard_bind_frac)."""
    Xall = np.vstack([DS[c]['X21'] for c in train_cases])
    yall = np.concatenate([DS[c]['y'] for c in train_cases])
    mu, sd = Xall.mean(0), Xall.std(0) + 1e-9
    sw_all = np.where(yall == 1, 5.0, 1.0)
    S_all, n_all = sw_all.sum(), len(yall)
    lam_pool = 1.0 * S_all / n_all
    w_pool, b_pool, _, _ = train_ridge_ms(Xall, yall, mu, sd, lam_pool, iters=6000)
    regs = {}
    for reg in ('quiet', 'normal', 'viral'):
        tc = [c for c in train_cases if kind_of(DS[c]['pf']) == reg]
        Xr = np.vstack([DS[c]['X21'] for c in tc])
        yr = np.concatenate([DS[c]['y'] for c in tc])
        swr = np.where(yr == 1, 5.0, 1.0)
        lam_r = 1.0 * swr.sum() / len(yr)
        w_r, b_r, H_r, _ = train_ridge_ms(Xr, yr, mu, sd, lam_r, iters=6000)
        regs[reg] = (w_r, b_r, H_r, tc)
    # per-coefficient DL tau^2 across the 3 regimes
    R = 3
    tau2 = np.zeros(Xall.shape[1])
    ses = {}
    for reg, (w_r, b_r, H_r, tc) in regs.items():
        try:
            cov = np.linalg.inv(H_r)
            ses[reg] = np.sqrt(np.maximum(np.diag(cov), 0.0))
        except np.linalg.LinAlgError:
            ses[reg] = np.full(Xall.shape[1], 1.0)
    for j in range(Xall.shape[1]):
        ws = np.array([regs[r][0][j] for r in ('quiet', 'normal', 'viral')])
        v = np.array([ses[r][j] ** 2 for r in ('quiet', 'normal', 'viral')])
        wts = 1.0 / np.maximum(v, 1e-12)
        wbar = float(np.sum(wts * ws) / np.sum(wts))
        Q = float(np.sum(wts * (ws - wbar) ** 2))
        C = float(np.sum(wts) - np.sum(wts ** 2) / np.sum(wts))
        tau2[j] = max(0.0, (Q - (R - 1)) / C) if C > 0 else 0.0
    out = {}
    for reg, (w_r, b_r, H_r, tc) in regs.items():
        se = ses[reg]
        B = se ** 2 / (se ** 2 + tau2 + 1e-12)
        B = np.clip(B, 0.0, 1.0)
        w_used = (1 - B) * w_r + B * w_pool
        if guard:
            pull = w_used - w_r
            cap = 2.0 * se
            w_used = w_r + np.clip(pull, -cap, cap)
            bind = float(np.mean(np.abs(pull) > cap + 1e-12))
        else:
            bind = 0.0
        out[reg] = (w_used, b_r, float(np.mean(B)), bind)
    return out, mu, sd, tau2

# ================================================================ (a) UCB / OLS log-multiplier
def ols_fit(train_cases):
    """OLS log-multiplier on standardised X21. Returns (beta, mu, sd,
    sigma_pooled, XtX_inv, sigma_by_regime)."""
    X = np.vstack([DS[c]['X21'] for c in train_cases])
    y = np.concatenate([DS[c]['ym'] for c in train_cases])
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xs = (X - mu) / sd
    Xd = np.hstack([Xs, np.ones((len(Xs), 1))])
    beta, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    resid = y - Xd @ beta
    n, d = Xd.shape
    sigma = float(np.sqrt(np.sum(resid ** 2) / max(n - d, 1)))
    XtX_inv = np.linalg.pinv(Xd.T @ Xd)
    # per-regime residual SD (sensitivity check; brief's noise warning)
    sig_reg = {}
    off = 0
    for c in train_cases:
        nc = len(DS[c]['y'])
        r = resid[off:off + nc]
        reg = kind_of(DS[c]['pf'])
        sig_reg.setdefault(reg, []).append(r)
        off += nc
    sigma_reg = {r: float(np.sqrt(np.sum(np.concatenate(v) ** 2) /
                                   max(sum(len(x) for x in v) - 1, 1)))
                 for r, v in sig_reg.items()}
    return beta, mu, sd, sigma, XtX_inv, sigma_reg

def ucb_scores(cid, train_cases, k, sigma_mode='pooled'):
    """score = mean + k * sigma * sqrt(1 + leverage). sigma_mode:
    'pooled' (one sigma for all games) or 'regime' (sigma of the test
    case's regime, from training residuals). k=0 -> pure OLS-mean rank."""
    beta, mu, sd, sigma, XtX_inv, sigma_reg = ols_fit(train_cases)
    d = DS[cid]
    Xs = (d['X21'] - mu) / sd
    Xd = np.hstack([Xs, np.ones((len(Xs), 1))])
    mean = Xd @ beta
    lev = np.einsum('ij,jk,ik->i', Xd, XtX_inv, Xd)
    lev = np.maximum(lev, 0.0)
    sig = sigma if sigma_mode == 'pooled' else sigma_reg.get(kind_of(d['pf']), sigma)
    s = mean + k * sig * np.sqrt(1.0 + lev)
    return {i: float(v) for i, v in zip(d['ids'], s)}, sigma, sigma_reg

# ================================================================ (d) excess growth (d2 reference)
def d2_drift_ref(train_cases):
    """Training-only drift reference by day index: median over training
    cases of that case's in-snapshot drift[t] and sd[t]."""
    dr = np.median([DS[c]['drift'] for c in train_cases], axis=0)
    sdr = np.median([DS[c]['sd'] for c in train_cases], axis=0)
    return dr, sdr

def excess_d2(cid, train_cases):
    dr, sdr = d2_drift_ref(train_cases)
    d = DS[cid]
    return np.array([excess_feats(g, dr, sdr) for g in d['games']], float)

EXC_NAMES = ['exc_cum', 'exc_l3', 'exc_z', 'exc_cum_mean', 'exc_l3_mean']

def exc_smap(cid, train_cases, feat_idx, mode):
    """id -> excess feature value. mode 'd1' (in-snapshot drift) or
    'd2' (training-only drift reference)."""
    d = DS[cid]
    if mode == 'd1':
        vals = d['exc_d1'][:, feat_idx]
    else:
        vals = excess_d2(cid, train_cases)[:, feat_idx]
    return {i: float(v) for i, v in zip(d['ids'], vals)}

# ================================================================ RUN
log('=== REF6 harvest: UCB / shrinkage / stability / excess growth ===')
log('protocol: strict 9-fold LOSO, train = other 8 BREAKOUT cases only; dead via gate')
log('seed=%d; B_sub=%d; L1 lambda grid=%s; pi_thr=%s' % (SEED, B_SUB, LAM_GRID, PI_THR))
log('established games (visits>=25000) per case: ' +
    str({c: sum(1 for g in data[c]['games'] if g['visits'] >= 25000) for c in CASES}))
log('')

# ---- comparators (reproduced; gate numbers) ----
log('=== comparators (gate: v23 52, C4 54, H50-literal 54, H50-true 58*) ===')
log('v23 per-case (locked):', V23)
h50_fit = eval_smap(lambda cid: h50_smap(cid, BO))
summarize('H50-true FIT (train 9 BO)', h50_fit, register=False)
h50_loso = loso_smap(lambda cid, tr: h50_smap(cid, tr))
summarize('H50-true STRICT LOSO-9', h50_loso, register=False)
h50lit_loso = loso_smap(lambda cid, tr: h50lit_smap(cid, tr))
summarize('H50-LITERAL STRICT LOSO-9', h50lit_loso, register=False)
log('  * H50-true (58) is a component variant (v23_true inside H50), NOT the gate.')
log('')

# ================================================================ (c) STABILITY SELECTION
log('=== (c) STABILITY SELECTION — 21 FEAT2 features (B model family) ===')
log('--- (c1) full-9 diagnostic table (fit on all 9 BO; DIAGNOSTIC ONLY, not gate) ---')
freq9, mu9, sd9 = stability_table(BO, 'X21', FEAT2, B=100)
for j, name in enumerate(FEAT2):
    log('  %-14s lam=.005 %.2f  lam=.01 %.2f  lam=.02 %.2f' % (
        name, freq9[0.005][j], freq9[0.01][j], freq9[0.02][j]))
# top-3 features of the H50 B model by |w| — gate check (brief §3)
wB, _, _, _ = b_model(BO)
top3 = sorted(range(len(FEAT2)), key=lambda j: -abs(wB[j]))[:3]
log('  H50 B top-3 by |w|: ' +
    ', '.join('%s (|w|=%.2f, stab@.01=%.2f)' % (FEAT2[j], abs(wB[j]), freq9[0.01][j]) for j in top3))
log('  top-3 all below 0.6 stability? %s' % all(freq9[0.01][j] < 0.6 for j in top3))
log('  kept sets (lam=.01): ' +
    str({thr: [FEAT2[j] for j in range(len(FEAT2)) if freq9[0.01][j] >= thr] for thr in PI_THR}))
log('')

log('--- (c2) stability across REGIMES (full-9 diagnostic; subsample within regime) ---')
for reg in ('quiet', 'normal', 'viral'):
    tc = [c for c in BO if kind_of(DS[c]['pf']) == reg]
    fr, _, _ = stability_table(tc, 'X21', FEAT2, B=50)
    stable = [FEAT2[j] for j in range(len(FEAT2)) if fr[0.01][j] >= 0.6]
    log('  %-7s (cases %s): stable@.6 = %s' % (reg, tc, stable))
    log('     freq@.01: ' + str({FEAT2[j]: round(float(fr[0.01][j]), 2)
                                  for j in range(len(FEAT2)) if fr[0.01][j] >= 0.3}))
log('')

log('--- (c3) 43 rich features (C4 family) — full-9 diagnostic ---')
freq43, _, _ = stability_table(BO, 'X43', FEAT85, B=50)
for j, name in enumerate(FEAT85):
    if freq43[0.01][j] >= 0.3:
        log('  %-14s lam=.005 %.2f  lam=.01 %.2f  lam=.02 %.2f' % (
            name, freq43[0.005][j], freq43[0.01][j], freq43[0.02][j]))
log('  kept@.6 (lam=.01): %s' % [FEAT85[j] for j in range(len(FEAT85)) if freq43[0.01][j] >= 0.6])
log('  kept@.6 count: %d/43; features <0.3 at lam=.01: %d/43' % (
    sum(1 for j in range(len(FEAT85)) if freq43[0.01][j] >= 0.6),
    sum(1 for j in range(len(FEAT85)) if freq43[0.01][j] < 0.3)))
log('')

log('--- (c4) Brief-#5 mechanism features through the same table (full-9 diagnostic) ---')
w_pinto9 = fit_pinto(BO, 30, 30)
for _cid in CASES:
    DS[_cid]['XMECH'] = mech_feat_matrix(_cid, pinto_w=w_pinto9)
freqM, _, _ = stability_table(BO, 'XMECH', MECH_NAMES, B=50)
for j, name in enumerate(MECH_NAMES):
    log('  %-16s lam=.005 %.2f  lam=.01 %.2f  lam=.02 %.2f' % (
        name, freqM[0.005][j], freqM[0.01][j], freqM[0.02][j]))
log('  kept@.6 (lam=.01): %s' % [MECH_NAMES[j] for j in range(len(MECH_NAMES)) if freqM[0.01][j] >= 0.6])
log('  NOTE: PINTO pred here uses fit-on-9 weights (diagnostic only); per-fold')
log('  stability would refit PINTO inside each training fold.')
log('')
log('--- (c5) STABLE-B: per-fold stability (training folds only) -> refit B on kept feats -> H50 ---')
def stable_b_from_freq(cid, train_cases, freq, pi_thr, Xkey='X21', names=FEAT2):
    """Refit the team's L2 logistic on the kept features only; id->z map."""
    kept = [j for j in range(len(names)) if freq[0.01][j] >= pi_thr]
    if len(kept) == 0:
        kept = list(range(len(names)))
    Xtr = np.vstack([DS[c][Xkey][:, kept] for c in train_cases])
    ytr = np.concatenate([DS[c]['y'] for c in train_cases])
    m = train_logistic_w(Xtr, ytr, l2=1.0, cw=5.0, iters=6000, lr=0.05)
    w, b, mu2, sd2 = m
    d = DS[cid]
    z = (d[Xkey][:, kept] - mu2) / sd2 @ w + b
    return {i: float(v) for i, v in zip(d['ids'], z)}, kept

def stable_h50_from_freq(cid, train_cases, freq, pi_thr):
    zmap, kept = stable_b_from_freq(cid, train_cases, freq, pi_thr)
    d = DS[cid]
    pB = pct_rank([zmap[i] for i in d['ids']])
    vs = v23_true_scores(d['games'])
    pv = pct_rank([vs.get(i, -1.0) for i in d['ids']])
    return {i: 0.5 * a + 0.5 * c for i, a, c in zip(d['ids'], pB, pv)}, kept

# FIT (diagnostic): stability computed once on all 9 BO cases
for thr in (0.6, 0.7, 0.8):
    per_f, kept_f = {}, None
    for cid in CASES:
        sm, kept_f = stable_h50_from_freq(cid, BO, freq9, thr)
        per_f[cid] = score(picks_from_smap(DS[cid]['ids'], sm, DS[cid]['pf']), DS[cid]['bo'])
    summarize('H50-stable pi>=%.1f FIT*' % thr, per_f,
              extra='kept=%d/21' % len(kept_f), register=False)
# LOSO: one stability computation per outer fold, reused across thresholds
fold_freq = {}
for cid in BO:
    tr = [c for c in BO if c != cid]
    fold_freq[cid], _, _ = stability_table(tr, 'X21', FEAT2, B=B_SUB)
for thr in (0.6, 0.7, 0.8):
    per_l, kept_log = {}, {}
    for cid in BO:
        tr = [c for c in BO if c != cid]
        sm, kept = stable_h50_from_freq(cid, tr, fold_freq[cid], thr)
        kept_log[cid] = len(kept)
        per_l[cid] = score(picks_from_smap(DS[cid]['ids'], sm, DS[cid]['pf']), DS[cid]['bo'])
    for c in DEAD:
        per_l[c] = 1.0
    summarize('H50-stable pi>=%.1f LOSO-9' % thr, per_l,
              extra='kept per fold %s' % kept_log)
# stable-B alone (no v23 blend), LOSO only, pi>=0.6, reusing fold_freq
per_b = {}
for cid in BO:
    tr = [c for c in BO if c != cid]
    zm, _ = stable_b_from_freq(cid, tr, fold_freq[cid], 0.6)
    per_b[cid] = score(picks_from_smap(DS[cid]['ids'], zm, DS[cid]['pf']), DS[cid]['bo'])
for c in DEAD:
    per_b[c] = 1.0
summarize('stable-B pi>=0.6 alone LOSO-9', per_b)
log('  * H50-stable FIT uses stability computed on all 9 cases (diagnostic only).')
log('')

# ================================================================ (b) SHRINKAGE
log('=== (b) SHRINKAGE EMPIRICAL-BAYES ===')
log('--- (b-ii) type-II MLE lambda for the 21-weight logistic (Laplace) ---')
lam_fit, scores_fit, _, _ = type2_lambda(BO)
log('  FIT (9 BO): lambda_ML=%s  logML per lambda=%s' % (lam_fit, scores_fit))
n_all = sum(len(DS[c]['y']) for c in BO)
S_all = sum(np.where(DS[c]['y'] == 1, 5.0, 1.0).sum() for c in BO)
log('  team l2=1 equivalent lam_sum = S/n = %.2f (S=%.0f n=%d)' % (S_all / n_all, S_all, n_all))

def type2_b_smap(cid, train_cases, lam=None):
    X = np.vstack([DS[c]['X21'] for c in train_cases])
    y = np.concatenate([DS[c]['y'] for c in train_cases])
    mu, sd = X.mean(0), X.std(0) + 1e-9
    if lam is None:
        lam, _, _, _ = type2_lambda(train_cases)
    w, b, _, _ = train_ridge_ms(X, y, mu, sd, lam, iters=6000)
    d = DS[cid]
    z = (d['X21'] - mu) / sd @ w + b
    return {i: float(v) for i, v in zip(d['ids'], z)}, lam

def type2_h50_smap(cid, train_cases, lam=None):
    zmap, lam_used = type2_b_smap(cid, train_cases, lam)
    d = DS[cid]
    pB = pct_rank([zmap[i] for i in d['ids']])
    vs = v23_true_scores(d['games'])
    pv = pct_rank([vs.get(i, -1.0) for i in d['ids']])
    return {i: 0.5 * a + 0.5 * c for i, a, c in zip(d['ids'], pB, pv)}, lam_used

per_f, lam_f = {}, None
for cid in CASES:
    sm, lam_f = type2_h50_smap(cid, BO)
    per_f[cid] = score(picks_from_smap(DS[cid]['ids'], sm, DS[cid]['pf']), DS[cid]['bo'])
summarize('H50-typeII-lambda FIT*', per_f, extra='lambda_ML=%s' % lam_f, register=False)
per_l, lam_log = {}, {}
for cid in BO:
    tr = [c for c in BO if c != cid]
    sm, lam_used = type2_h50_smap(cid, tr)
    lam_log[cid] = lam_used
    per_l[cid] = score(picks_from_smap(DS[cid]['ids'], sm, DS[cid]['pf']), DS[cid]['bo'])
for c in DEAD:
    per_l[c] = 1.0
summarize('H50-typeII-lambda LOSO-9', per_l, extra='lambda per fold %s' % lam_log)
per_b = {}
for cid in BO:
    tr = [c for c in BO if c != cid]
    zm, _ = type2_b_smap(cid, tr)
    per_b[cid] = score(picks_from_smap(DS[cid]['ids'], zm, DS[cid]['pf']), DS[cid]['bo'])
for c in DEAD:
    per_b[c] = 1.0
summarize('B-typeII-lambda alone LOSO-9', per_b)
# CONTROL: converged ridge at the team's lambda (isolates the convergence
# effect from the lambda_ML effect — the team's fitter is under-converged).
def convteam_smap(cid, train_cases, blend_v23):
    X = np.vstack([DS[c]['X21'] for c in train_cases])
    y = np.concatenate([DS[c]['y'] for c in train_cases])
    mu, sd = X.mean(0), X.std(0) + 1e-9
    sw = np.where(y == 1, 5.0, 1.0)
    lam = 1.0 * sw.sum() / len(y)
    w, b, _, _ = train_ridge_ms(X, y, mu, sd, lam, iters=6000)
    d = DS[cid]
    z = (d['X21'] - mu) / sd @ w + b
    if not blend_v23:
        return {i: float(v) for i, v in zip(d['ids'], z)}
    pB = pct_rank(z)
    vs = v23_true_scores(d['games'])
    pv = pct_rank([vs.get(i, -1.0) for i in d['ids']])
    return {i: 0.5 * a + 0.5 * c for i, a, c in zip(d['ids'], pB, pv)}
summarize('B-convTeam-lambda alone LOSO-9',
          loso_smap(lambda cid, tr: convteam_smap(cid, tr, False)))
summarize('H50-convTeam-lambda LOSO-9',
          loso_smap(lambda cid, tr: convteam_smap(cid, tr, True)))
log('  * H50-typeII FIT picks lambda on all 9 cases (diagnostic only).')
log('')

log('--- (b-i) per-regime coefficients shrunk to pooled (DL B + Efron guard) ---')
def regime_smap(cid, train_cases, guard, blend_v23):
    out, mu, sd, tau2 = regime_shrunk_weights(train_cases, guard=guard)
    d = DS[cid]
    reg = kind_of(d['pf'])
    w_used, b_r, Bmean, bind = out[reg]
    z = (d['X21'] - mu) / sd @ w_used + b_r
    zmap = {i: float(v) for i, v in zip(d['ids'], z)}
    if not blend_v23:
        return zmap, (reg, round(Bmean, 3), round(bind, 3))
    pB = pct_rank(z)
    vs = v23_true_scores(d['games'])
    pv = pct_rank([vs.get(i, -1.0) for i in d['ids']])
    return {i: 0.5 * a + 0.5 * c for i, a, c in zip(d['ids'], pB, pv)}, (reg, round(Bmean, 3), round(bind, 3))

for guard in (True, False):
    for blend in (True, False):
        tag = 'H50-regime-shrunk%s' % ('+guard' if guard else '-noguard') if blend else \
              'B-regime-shrunk%s' % ('+guard' if guard else '-noguard')
        per_l, info = {}, {}
        for cid in BO:
            tr = [c for c in BO if c != cid]
            sm, inf = regime_smap(cid, tr, guard, blend)
            info[cid] = inf
            per_l[cid] = score(picks_from_smap(DS[cid]['ids'], sm, DS[cid]['pf']), DS[cid]['bo'])
        for c in DEAD:
            per_l[c] = 1.0
        summarize('%s LOSO-9' % tag, per_l,
                  extra='(regime, Bmean, guard-bind) per fold %s' % info)
log('')
log('--- (b-iii) shrunk LOSO comparison (James-Stein across candidates) ---')
# Per-case LOSO scores of the headline candidates; shrink each candidate's
# mean toward the grand mean across candidates (B from within/between var).
CANDS = {
    'v23': V23,
    'H50-literal': h50lit_loso,
    'H50-true': h50_loso,
}
def shrunk_means(cands):
    names = list(cands)
    M = np.array([[cands[n][c] for c in BO] for n in names], float)
    grand = float(M.mean())
    within = float(np.mean(np.var(M, axis=1, ddof=1)))
    between = float(np.var(M.mean(axis=1), ddof=1))
    tau2 = max(between - within / len(BO), 0.0)
    B = within / (within + tau2 * len(BO)) if (within + tau2 * len(BO)) > 0 else 0.0
    out = {}
    for i, n in enumerate(names):
        m = float(M[i].mean())
        out[n] = (round(m, 4), round(grand + (1 - B) * (m - grand), 4))
    return out, round(grand, 4), round(B, 3), round(within, 4), round(max(tau2, 0.0), 4)
sm, grand, Bsh, within, tau2 = shrunk_means(CANDS)
log('  grand mean=%.4f within-var=%.4f tau2=%.4f B=%.3f' % (grand, within, tau2, Bsh))
for n, (raw, shr) in sm.items():
    log('  %-14s raw LOSO mean=%.4f  shrunk mean=%.4f' % (n, raw, shr))
log('  reading: a 2-point proxy lead over 9 noisy folds shrinks toward the')
log('  grand mean by factor (1-B); if the shrunk means tie, the lead is noise.')
log('')



# ================================================================ (a) UCB
log('=== (a) RANKING UPSIDE / UCB (OLS log-multiplier + leverage bound) ===')
log('HONEST NOTE: a single pooled sigma with no per-game term is a constant')
log('shift and CANNOT change any ranking; the operative per-game term is the')
log('leverage sqrt(1+h_i) of the standard upper prediction bound. True')
log('quantile regression needs an LP solver — NOT stdlib.')
beta9, mu9o, sd9o, sig9, _, sigreg9 = ols_fit(BO)
log('  FIT (9 BO): pooled sigma=%.4f  sigma by regime=%s' % (sig9, {k: round(v, 4) for k, v in sigreg9.items()}))
KGRID = (0.0, 0.25, 0.5, 0.84, 1.0, 1.5, 2.0)
for k in KGRID:
    per_f = eval_smap(lambda cid, k=k: ucb_scores(cid, BO, k)[0])
    summarize('UCB k=%.2f FIT*' % k, per_f, register=False)
    per_l = loso_smap(lambda cid, tr, k=k: ucb_scores(cid, tr, k)[0])
    summarize('UCB k=%.2f LOSO-9' % k, per_l)
log('  * UCB FIT uses OLS fitted on all 9 cases (diagnostic only).')
log('--- (a) per-regime sigma sensitivity (brief noise check) ---')
for k in (0.84, 1.0):
    per_l = loso_smap(lambda cid, tr, k=k: ucb_scores(cid, tr, k, sigma_mode='regime')[0])
    summarize('UCB-regime-sigma k=%.2f LOSO-9' % k, per_l)
log('--- (a) nested k (inner LOSO on the 8 training cases) ---')
per_n, picks_n = {}, {}
for cid in BO:
    tr = [c for c in BO if c != cid]
    best_k, best_m = None, -1
    for k in KGRID:
        tot = 0.0
        for ic in tr:
            itr = [c for c in tr if c != ic]
            tot += score(picks_from_smap(DS[ic]['ids'], ucb_scores(ic, itr, k)[0], DS[ic]['pf']),
                         DS[ic]['bo'])
        tot /= len(tr)
        if tot > best_m + 1e-12:
            best_m, best_k = tot, k
    picks_n[cid] = (best_k, round(best_m, 4))
    per_n[cid] = score(picks_from_smap(DS[cid]['ids'], ucb_scores(cid, tr, best_k)[0], DS[cid]['pf']),
                       DS[cid]['bo'])
for c in DEAD:
    per_n[c] = 1.0
log('  UCB nested inner k picks per outer fold: %s' % picks_n)
summarize('UCB NESTED-LOSO-9', per_n, nested_proxy=proxy_points(per_n))
log('--- (a) blends: w*pct(UCB k=0.84) + (1-w)*pct(H50) ---')
for w in (0.1, 0.2, 0.3):
    per_l = {}
    for cid in BO:
        tr = [c for c in BO if c != cid]
        mm, _, _ = ucb_scores(cid, tr, 0.84)
        hm = h50_smap(cid, tr)
        per_l[cid] = score(picks_from_smap(DS[cid]['ids'], blend_smap(mm, hm, w), DS[cid]['pf']),
                           DS[cid]['bo'])
    for c in DEAD:
        per_l[c] = 1.0
    summarize('blend UCB0.84 w=%.1f vs H50-true LOSO-9' % w, per_l)
per_l = {}
for cid in BO:
    tr = [c for c in BO if c != cid]
    mm, _, _ = ucb_scores(cid, tr, 0.84)
    hm = h50lit_smap(cid, tr)
    per_l[cid] = score(picks_from_smap(DS[cid]['ids'], blend_smap(mm, hm, 0.2), DS[cid]['pf']),
                       DS[cid]['bo'])
for c in DEAD:
    per_l[c] = 1.0
summarize('blend UCB0.84 w=0.2 vs H50-LIT LOSO-9', per_l)
log('--- (a) nested (k, w) blend vs H50-true ---')
per_n, picks_n = {}, {}
for cid in BO:
    tr = [c for c in BO if c != cid]
    best, best_m = None, -1
    for k in KGRID:
        for w in (0.0, 0.1, 0.2, 0.3):
            tot = 0.0
            for ic in tr:
                itr = [c for c in tr if c != ic]
                mm, _, _ = ucb_scores(ic, itr, k)
                hm = h50_smap(ic, itr, iters=4000)
                tot += score(picks_from_smap(DS[ic]['ids'], blend_smap(mm, hm, w), DS[ic]['pf']),
                             DS[ic]['bo'])
            tot /= len(tr)
            if tot > best_m + 1e-12:
                best_m, best = tot, (k, w)
    picks_n[cid] = (best, round(best_m, 4))
    mm, _, _ = ucb_scores(cid, tr, best[0])
    hm = h50_smap(cid, tr)
    per_n[cid] = score(picks_from_smap(DS[cid]['ids'], blend_smap(mm, hm, best[1]), DS[cid]['pf']),
                       DS[cid]['bo'])
for c in DEAD:
    per_n[c] = 1.0
log('  blend UCB nested inner (k,w) picks per outer fold: %s' % picks_n)
summarize('blend UCB NESTED(k,w) LOSO-9', per_n, nested_proxy=proxy_points(per_n))
log('')

# ================================================================ (d) EXCESS GROWTH
log('=== (d) EXCESS GROWTH RELATIVE TO PLATFORM ===')
log('established = visits >= 25000 (in-snapshot daily visits only = inputs).')
log('d1 = drift/SD from the test snapshot own established games;')
log('d2 = drift/SD reference = median over TRAINING cases by day index (strict gate).')
# univariate AUC of the excess features (pooled p01-p09, eligible games)
labs = np.concatenate([DS[c]['y'] for c in BO])
for mode in ('d1', 'd2'):
    for j, name in enumerate(EXC_NAMES):
        if mode == 'd1':
            vals = np.concatenate([DS[c]['exc_d1'][:, j] for c in BO])
        else:
            vals = np.concatenate([excess_d2(c, [x for x in BO if x != c])[:, j] for c in BO])
        log('  %-12s %-14s AUC=%.3f' % (mode, name, auc(labs, vals)))
log('')
# standalone rankers
for mode in ('d1', 'd2'):
    for j, name in enumerate(EXC_NAMES):
        per_l = loso_smap(lambda cid, tr, j=j, mode=mode: exc_smap(cid, tr, j, mode))
        summarize('excess-%s %s alone LOSO-9' % (mode, name), per_l)
log('')
# blends vs H50-true (exc_cum, exc_z only, w=0.1/0.2)
for mode in ('d1', 'd2'):
    for j, name in ((0, 'exc_cum'), (2, 'exc_z')):
        for w in (0.1, 0.2):
            per_l = {}
            for cid in BO:
                tr = [c for c in BO if c != cid]
                mm = exc_smap(cid, tr, j, mode)
                hm = h50_smap(cid, tr)
                per_l[cid] = score(picks_from_smap(DS[cid]['ids'], blend_smap(mm, hm, w), DS[cid]['pf']),
                                   DS[cid]['bo'])
            for c in DEAD:
                per_l[c] = 1.0
            summarize('blend excess-%s %s w=%.1f vs H50-true LOSO-9' % (mode, name, w), per_l)
log('')
# B + excess features inside the logistic (3 excess feats added to X21)
def bplus_exc_smap(cid, train_cases, mode):
    d = DS[cid]
    if mode == 'd1':
        Xtr_e = np.vstack([DS[c]['exc_d1'][:, :3] for c in train_cases])
        Xe = d['exc_d1'][:, :3]
    else:
        Xtr_e = np.vstack([excess_d2(c, train_cases)[:, :3] for c in train_cases])
        Xe = excess_d2(cid, train_cases)[:, :3]
    Xtr = np.hstack([np.vstack([DS[c]['X21'] for c in train_cases]), Xtr_e])
    ytr = np.concatenate([DS[c]['y'] for c in train_cases])
    m = train_logistic_w(Xtr, ytr, l2=1.0, cw=5.0, iters=6000, lr=0.05)
    w_, b_, mu_, sd_ = m
    X = np.hstack([d['X21'], Xe])
    z = (X - mu_) / sd_ @ w_ + b_
    return {i: float(v) for i, v in zip(d['ids'], z)}
for mode in ('d1', 'd2'):
    per_l = loso_smap(lambda cid, tr, mode=mode: bplus_exc_smap(cid, tr, mode))
    summarize('B+excess(3)-%s LOSO-9' % mode, per_l)
    # also blended with v23 (H50-style)
    per_l2 = {}
    for cid in BO:
        tr = [c for c in BO if c != cid]
        zm = bplus_exc_smap(cid, tr, mode)
        d = DS[cid]
        pB = pct_rank([zm[i] for i in d['ids']])
        vs = v23_true_scores(d['games'])
        pv = pct_rank([vs.get(i, -1.0) for i in d['ids']])
        sm = {i: 0.5 * a + 0.5 * c for i, a, c in zip(d['ids'], pB, pv)}
        per_l2[cid] = score(picks_from_smap(d['ids'], sm, d['pf']), d['bo'])
    for c in DEAD:
        per_l2[c] = 1.0
    summarize('H50+B+excess(3)-%s LOSO-9' % mode, per_l2)
log('')

# ---- excess features through the stability table (brief §4 gate) ----
log('--- (d) excess-feature stability (full-9 diagnostic, d1 values) ---')
for _cid in CASES:
    DS[_cid]['XEXC'] = DS[_cid]['exc_d1'][:, :3]
freqE, _, _ = stability_table(BO, 'XEXC', ['exc_cum', 'exc_l3', 'exc_z'], B=50)
for j, name in enumerate(['exc_cum', 'exc_l3', 'exc_z']):
    log('  %-10s lam=.005 %.2f  lam=.01 %.2f  lam=.02 %.2f' % (
        name, freqE[0.005][j], freqE[0.01][j], freqE[0.02][j]))
log('')

# ================================================================ ex1 smoke checks
log('=== ex1 check (fit models; expected ranked ["g114"]) ===')
def ex1_pick(score_map):
    order = sorted(ex1_ids, key=lambda i: (-score_map[i], i))
    return order[:10]
mB = b_model(BO)
w_, b_, mu_, sd_ = mB
z = (ex1_X21 - mu_) / sd_ @ w_ + b_
pB = pct_rank(z)
vs = v23_true_scores(ex1_games)
pv = pct_rank([vs.get(i, -1.0) for i in ex1_ids])
h50_ex = {i: 0.5 * a + 0.5 * c for i, a, c in zip(ex1_ids, pB, pv)}
log('  H50-true fit ex1 picks:', ex1_pick(h50_ex))
# UCB on ex1 (OLS fit on 9 BO; ex1 is 7-day so leverage uses 14-dim design
# with left-padded zeros — smoke check only)
beta9b, mu9b, sd9b, sig9b, XtX9, _ = ols_fit(BO)
ex1_Xd = np.hstack([(ex1_X21 - mu9b) / sd9b, np.ones((len(ex1_X21), 1))])
ex1_mean = ex1_Xd @ beta9b
ex1_lev = np.maximum(np.einsum('ij,jk,ik->i', ex1_Xd, XtX9, ex1_Xd), 0.0)
ucb_ex = {i: float(m + 0.84 * sig9b * math.sqrt(1 + h))
          for i, m, h in zip(ex1_ids, ex1_mean, ex1_lev)}
log('  UCB k=0.84 fit ex1 picks:', ex1_pick(ucb_ex))
# stable-B ex1 (pi>=0.6, stability on 9 — diagnostic)
# proper ex1 stable-B: stability on BO then B fit on BO with kept feats
freq_ex, _, _ = stability_table(BO, 'X21', FEAT2, B=50)
kept_ex = [j for j in range(len(FEAT2)) if freq_ex[0.01][j] >= 0.6]
Xtr_ex = np.vstack([DS[c]['X21'][:, kept_ex] for c in BO])
ytr_ex = np.concatenate([DS[c]['y'] for c in BO])
m_ex = train_logistic_w(Xtr_ex, ytr_ex, l2=1.0, cw=5.0, iters=6000, lr=0.05)
w_e, b_e, mu_e, sd_e = m_ex
z_ex = (ex1_X21[:, kept_ex] - mu_e) / sd_e @ w_e + b_e
log('  stable-B pi>=0.6 fit ex1 picks (kept %d/21):' % len(kept_ex),
    ex1_pick({i: float(v) for i, v in zip(ex1_ids, z_ex)}))
log('')

# ================================================================ variant registry
log('=== VARIANT REGISTRY (%d LOSO-evaluated variants) ===' % len(VARIANTS))
log('name | fit_proxy | LOSO_proxy | nested_proxy | LOSO mean | bars | worst regr vs v23')
for v in sorted(VARIANTS, key=lambda x: -x[2]):
    log('  %-38s fit=%s loso=%d nested=%s mean=%s bars=%s worst_regr=%s' % (
        v[0], v[1], v[2], v[3], v[4], v[5], v[6]))
log('')
log('TOTAL wall %.1fs' % (time.time() - T0))
log('DONE')
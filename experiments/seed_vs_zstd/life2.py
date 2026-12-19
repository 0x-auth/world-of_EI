"""Organism life 2, as PREREGISTRATION_life2.md says. Usage: life2.py dev | life2.py test <eta>
Coders are the same as run.py; only the step size eta is now a parameter. Data stays in data/ (local only)."""
import json, glob, math, sys
import numpy as np
sys.path.insert(0, '/home/claude/world-of_EI/organism')
from organism.core import tokens, threads_from_events, split_gaps, build_vocab

mode = sys.argv[1]
TRAIN, TEST = ({'2026-06', '2026-07', '2026-08'}, {'2026-09'}) if mode == 'dev' else ({'2026-02', '2026-03', '2026-04'}, {'2026-05'})
rows = [json.loads(l) for f in sorted(glob.glob('/home/claude/seedtest/data/*.jsonl')) for l in open(f)]
def sessions(months):
    ev = [(r['c'], r['t'], r['o'], r['x']) for r in rows if r['t'][:7] in months]
    return split_gaps(threads_from_events(ev), 6)
tr, te = sessions(TRAIN), sessions(TEST)
vocab, _ = build_vocab(tr, size=4000, min_df=3, max_df=0.3)
V = len(vocab); idx = {w: i for i, w in enumerate(vocab)}
def sets(chats):
    out = []
    for c in chats:
        ms = [np.array(sorted(idx[w] for w in tokens(t) if w in idx), np.int64) for _, _, t in c['msgs']]
        ms = [m for m in ms if len(m)]
        if ms: out.append(ms)
    return out
TR, TE = sets(tr), sets(te); ntest = sum(len(s) for s in TE)

gamma = lambda k: 2 * int(math.log2(k)) + 1
def setbits(p, ids):
    k = len(ids)
    return float(-np.log2(np.maximum(p[ids], 1e-300)).sum()) - math.lgamma(k + 1) / math.log(2) + gamma(k)
def ctx_next(ctx, ids, alpha=0.5):
    ctx *= alpha; ctx[ids] += (1 - alpha) / len(ids); ctx /= ctx.sum(); ctx[ctx < 1e-3] = 0

class Org:
    def __init__(s, eta):
        s.eta = eta; s.W = np.zeros((V, V), np.float32); np.fill_diagonal(s.W, 2.0); s.b = np.zeros(V, np.float32)
    def p(s, ctx):
        nz = np.flatnonzero(ctx)
        z = s.b + (ctx[nz] @ s.W[nz] if len(nz) else 0); z = z - z.max(); e = np.exp(z.astype(np.float64)); return e / e.sum(), nz
    def learn(s, ctx, nz, p, ids):
        y = np.zeros(V); y[ids] = 1.0 / len(ids); g = (s.eta * (y - p)).astype(np.float32)
        s.W[nz] += np.outer(ctx[nz], g); s.b += g
def run_org(org, data, score):
    bits = 0.0
    for sess in data:
        ctx = np.zeros(V, np.float32)
        for ids in sess:
            p, nz = org.p(ctx)
            if score: bits += setbits(p, ids)
            if len(nz): org.learn(ctx, nz, p, ids)
            ctx_next(ctx, ids)
    return bits

class Count:
    def __init__(s):
        s.U = np.zeros(V); s.C = np.zeros((V, V), np.float32); s.R = np.zeros(V)
    def p(s, ctx):
        pu = (s.U + 0.5) / (s.U.sum() + 0.5 * V); nz = np.flatnonzero(ctx)
        if not len(nz): return pu
        pc = (ctx[nz].astype(np.float64) / (s.R[nz] + 0.1 * V)) @ (s.C[nz].astype(np.float64) + 0.1)
        return 0.5 * pu + 0.5 * pc
    def learn(s, ctx, ids):
        s.U[ids] += 1; nz = np.flatnonzero(ctx)
        if len(nz): s.C[np.ix_(nz, ids)] += 1; s.R[nz] += len(ids)
def run_count(m, data, score):
    bits = 0.0
    for sess in data:
        ctx = np.zeros(V, np.float32)
        for ids in sess:
            if score: bits += setbits(m.p(ctx), ids)
            m.learn(ctx, ids); ctx_next(ctx, ids)
    return bits
def uni(data, U, score):
    b = 0.0
    for s in data:
        for ids in s:
            if score: b += setbits((U + 0.5) / (U.sum() + 0.5 * V), ids)
            U[ids] += 1
    return b

out = {'mode': mode, 'train_msgs': sum(map(len, TR)), 'test_msgs': ntest}
if mode == 'dev':
    GRID = [1, 0.3, 0.1, 0.03, 0.01]
    for e in GRID:
        o = Org(e); run_org(o, TR, False); out[f'org_seeded_eta_{e}'] = round(run_org(o, TE, True) / ntest, 3)
    out['chosen_eta'] = min(GRID, key=lambda e: out[f'org_seeded_eta_{e}'])
else:
    eta = float(sys.argv[2])
    o = Org(eta); run_org(o, TR, False); bs = run_org(o, TE, True)
    bn = run_org(Org(eta), TE, True)
    cm = Count(); run_count(cm, TR, False); bc = run_count(cm, TE, True)
    U = np.zeros(V); uni(TR, U, False); ut = uni(TE, U, True); un = uni(TE, np.zeros(V), True)
    bits = {'organism_seeded': bs, 'organism_newborn': bn, 'counting': bc, 'unigram_trained': ut, 'unigram_newborn': un}
    out.update(eta=eta, bits={k: round(v) for k, v in bits.items()},
               bits_per_msg={k: round(v / ntest, 2) for k, v in bits.items()}, pass_organism_beats_counting=bool(bs < bc))
print(json.dumps(out, indent=1)); json.dump(out, open(f'/home/claude/seedtest/life2_{mode}.json', 'w'), indent=1)

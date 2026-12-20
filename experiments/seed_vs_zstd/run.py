"""seed_vs_zstd: run exactly as PREREGISTRATION.md says. Data stays in data/ (local only)."""
import json, glob, math, sys, time
import numpy as np, zstandard as zstd
sys.path.insert(0, '/home/claude/world-of_EI/organism')
from organism.core import tokens, threads_from_events, split_gaps, build_vocab

rows = [json.loads(l) for f in sorted(glob.glob('/home/claude/seedtest/data/p*.jsonl')) for l in open(f)]
TRAIN = {'2026-06', '2026-07', '2026-08'}; TEST = {'2026-09'}
def sessions(months):
    ev = [(r['c'], r['t'], r['o'], r['x']) for r in rows if r['t'][:7] in months]
    return split_gaps(threads_from_events(ev), 6)
tr, te = sessions(TRAIN), sessions(TEST)
vocab, _ = build_vocab(tr, size=4000, min_df=3, max_df=0.3)
V = len(vocab); idx = {w: i for i, w in enumerate(vocab)}

def sets(chats):  # list of sessions, each a list of sorted id arrays (empty S skipped)
    out = []
    for c in chats:
        ms = [np.array(sorted(idx[w] for w in tokens(t) if w in idx), np.int64) for _, _, t in c['msgs']]
        ms = [m for m in ms if len(m)]
        if ms: out.append(ms)
    return out
TR, TE = sets(tr), sets(te)
ntest = sum(len(s) for s in TE)

gamma = lambda k: 2 * int(math.log2(k)) + 1
def setbits(p, ids):
    k = len(ids)
    return float(-np.log2(np.maximum(p[ids], 1e-300)).sum()) - math.lgamma(k + 1) / math.log(2) + gamma(k)

def ctx_next(ctx, ids, alpha=0.5):  # the organism's own context rule (core.live)
    ctx *= alpha; ctx[ids] += (1 - alpha) / len(ids); ctx /= ctx.sum(); ctx[ctx < 1e-3] = 0

# ---- organism (core.Organism maths, p read before update; softmax(b) with no context) ----
class Org:
    def __init__(s):
        s.W = np.zeros((V, V), np.float32); np.fill_diagonal(s.W, 2.0); s.b = np.zeros(V, np.float32)
    def p(s, ctx):
        nz = np.flatnonzero(ctx)
        z = s.b + (ctx[nz] @ s.W[nz] if len(nz) else 0); z = z - z.max(); e = np.exp(z.astype(np.float64)); return e / e.sum(), nz
    def learn(s, ctx, nz, p, ids):
        y = np.zeros(V); y[ids] = 1.0 / len(ids); g = (1.0 * (y - p)).astype(np.float32)
        if len(nz): s.W[nz] += np.outer(ctx[nz], g)
        s.b += g

def run_org(org, data, score):
    bits = 0.0
    for sess in data:
        ctx = np.zeros(V, np.float32)
        for ids in sess:
            p, nz = org.p(ctx)
            if score: bits += setbits(p, ids)
            if len(nz): org.learn(ctx, nz, p, ids)   # core.live learns only when it has context
            ctx_next(ctx, ids)
    return bits

# ---- counting ----
class Count:
    def __init__(s):
        s.U = np.zeros(V); s.C = np.zeros((V, V), np.float32); s.R = np.zeros(V)
    def p(s, ctx):
        pu = (s.U + 0.5) / (s.U.sum() + 0.5 * V)
        nz = np.flatnonzero(ctx)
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

# ---- zstd ----
stream = lambda data: [('\n'.join(' '.join(vocab[i] for i in sorted(ids)) for ids in sess) + '\n').encode() for sess in data]
trs, tes = stream(TR), stream(TE)
test_bytes = b'\n'.join(tes)
d = zstd.train_dictionary(110 * 1024, trs, level=19)
z_dict = len(zstd.ZstdCompressor(level=19, dict_data=d).compress(test_bytes)) * 8
z_plain = len(zstd.ZstdCompressor(level=19).compress(test_bytes)) * 8
assert zstd.ZstdDecompressor(dict_data=d).decompress(zstd.ZstdCompressor(level=19, dict_data=d).compress(test_bytes)) == test_bytes

t0 = time.time()
cm = Count(); run_count(cm, TR, False); b_count = run_count(cm, TE, True)
o = Org(); run_org(o, TR, False); b_seed = run_org(o, TE, True)
nb = Org(); b_new = run_org(nb, TE, True)
res = {'train_sessions': len(TR), 'train_msgs': sum(map(len, TR)), 'test_sessions': len(TE), 'test_msgs': ntest,
       'vocab': V, 'test_stream_bytes': len(test_bytes), 'dict_bytes': len(d.as_bytes()),
       'bits': {'zstd+dict': z_dict, 'zstd_plain': z_plain, 'counting': round(b_count),
                'organism_seeded': round(b_seed), 'organism_newborn': round(b_new)},
       'seconds': round(time.time() - t0, 1)}
res['bits_per_msg'] = {k: round(v / ntest, 2) for k, v in res['bits'].items()}
res['primary_pass'] = b_seed < z_dict
res['secondary_organism_beats_counting'] = b_seed < b_count
print(json.dumps(res, indent=1)); json.dump(res, open('/home/claude/seedtest/results.json', 'w'), indent=1)

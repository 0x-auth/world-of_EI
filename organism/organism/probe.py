"""Probe one moment against a month (sealed-pair test). Scores every part of the month against the probe part
two ways: the organism's map (the same lift as core.part_links) and plain idf word overlap (cosine).
Unlike part_links, parts of the same original thread are allowed to link: the sealed pair lives in one chat.
Returns ranks and dates only, no message text."""
import numpy as np
from .core import tokens


def probe(chats, vocab, L, seed_thread, seed_time, cand_month, target_days, size=20, top=10):
    idx = {w: i for i, w in enumerate(vocab)}
    parts = [(i, s, min(s + size, len(c["msgs"]))) for i, c in enumerate(chats)
             for s in range(0, len(c["msgs"]), size) if len(c["msgs"][s:s + size]) >= 4]
    n = len(parts)
    def times(k):
        i, a, b = parts[k]
        return [m[0] or "" for m in chats[i]["msgs"][a:b]]
    seed = [k for k in range(n) if chats[parts[k][0]]["id"].split("#")[0] == seed_thread
            and any(t.startswith(seed_time) for t in times(k))]
    if not seed:
        return {"error": f"no part holds {seed_time} in thread {seed_thread}"}
    a = seed[0]
    cand = [k for k in range(n) if k != a and any(t.startswith(cand_month) for t in times(k))]
    if not cand:
        return {"error": f"no part in {cand_month}"}
    X = np.zeros((n, len(vocab)), np.float32)
    for k, (i, s, e) in enumerate(parts):
        for _, _, t in chats[i]["msgs"][s:e]:
            for w in tokens(t):
                if w in idx: X[k, idx[w]] = 1
    idf = (np.log((1 + n) / (1 + X.sum(0))) + 1).astype(np.float32)
    X *= idf
    Xn = X / np.maximum(X.sum(1, keepdims=True), 1e-9)
    Xs = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
    del X
    root = np.array([hash(chats[p[0]]["id"].split("#")[0]) for p in parts])
    Y = L.astype(np.float32) @ Xn.T                                   # V x n
    S = [a] + cand
    M = Xn[S] @ Y                                                     # |S| x n, map strength
    other = root[None, :] != root[np.array(S)][:, None]               # usual strength: against other threads
    row = (M * other).sum(1) / np.maximum(other.sum(1), 1)
    mean = max(float(np.mean(row)), 1e-12)
    lift = M[0, cand] / np.maximum(row[0] * row[1:] / mean, 1e-12)   # the probe against each candidate
    words = Xs[cand] @ Xs[a]
    def first_day(k): return min(t for t in times(k) if t)[:10]
    day = [first_day(k) for k in cand]
    rmap = (-lift).argsort().argsort() + 1
    rwrd = (-words).argsort().argsort() + 1
    tgt = [j for j, k in enumerate(cand) if any(t[:10] in target_days for t in times(k))]
    rows = [{"day": day[j], "thread": chats[parts[cand[j]][0]]["id"], "start": int(parts[cand[j]][1]),
             "map_rank": int(rmap[j]), "word_rank": int(rwrd[j])} for j in tgt]
    best = min(tgt, key=lambda j: rmap[j]) if tgt else None
    passed = bool(best is not None and rmap[best] <= top and rmap[best] < rwrd[best])
    order = np.argsort(-lift)[:top]
    tr = trail(chats, vocab, L, parts, Xn, Xs, Y, root, a, times, first_day)
    return {"trail": tr,"seed_part": {"thread": chats[parts[a][0]]["id"], "start": int(parts[a][1]), "day": first_day(a)},
            "candidates": len(cand), "targets": rows,
            "best_target": rows[tgt.index(best)] if best is not None else None,
            "map_top": [{"day": day[j], "thread": chats[parts[cand[j]][0]]["id"], "start": int(parts[cand[j]][1]),
                         "word_rank": int(rwrd[j])} for j in order],
            "verdict": "pass" if passed else "fail"}


def trail(chats, vocab, L, parts, Xn, Xs, Y, root, a, times, first_day, per_year=5, carry=6):
    """How the probe moment travels forward: for each later year, the parts the map links to it most
    strongly (the same lift as above, now against every later part, same thread allowed), with the
    word pairs that carry each link. Dates, threads and vocabulary only, no message text."""
    n = len(parts)
    seed_t = min(t for t in times(a) if t)
    later = [k for k in range(n) if k != a and (min((t for t in times(k) if t), default="") > seed_t)]
    if not later:
        return []
    m0 = Xn[a] @ Y                                                    # the probe's map strength to every part
    groups = {}
    for k, r in enumerate(root): groups.setdefault(r, []).append(k)
    ysum = Y.sum(1)
    row = np.zeros(n, np.float64)
    for r, ks in groups.items():                                      # usual strength against other threads
        row[ks] = Xn[ks] @ (ysum - Y[:, ks].sum(1))
    row /= max(n - min(len(v) for v in groups.values()), 1)
    later = np.array(later)
    lift = m0[later] / np.maximum(row[later], 1e-12)
    base = float(np.median(lift))
    words = Xs[later] @ Xs[a]
    years = np.array([first_day(k)[:4] for k in later])
    ta = np.flatnonzero(Xn[a] > 0)
    seed_root = root[a]
    out = []
    for y in sorted(set(years)):
        sel = np.flatnonzero(years == y)
        rw = (-words[sel]).argsort().argsort() + 1
        best = sel[np.argsort(-lift[sel])[:per_year]]
        picks = []
        for j in best:
            k = int(later[j]); c = chats[parts[k][0]]
            tb = np.flatnonzero(Xn[k] > 0); sub = L[np.ix_(ta, tb)]
            pairs = [[vocab[ta[i]], vocab[tb[jj]]] for i, jj in
                     zip(*np.unravel_index(np.argsort(-sub, axis=None)[:carry], sub.shape)) if sub[i, jj] > 0]
            picks.append({"day": first_day(k), "thread": c["id"], "title": c["title"], "acct": c["acct"],
                          "start": int(parts[k][1]), "same_thread": bool(root[k] == seed_root),
                          "strength": float(lift[j] / max(base, 1e-12)),
                          "word_rank": int(rw[list(sel).index(j)]), "of": int(len(sel)), "carried_by": pairs})
        out.append({"year": y, "parts": int(len(sel)), "top": picks})
    return out

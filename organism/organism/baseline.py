"""Baselines for the volume test (experiments/volume_cf/PREREGISTRATION.md): the organism, counting and
unigram live the same stream and are scored on the same predictions."""
import numpy as np
from .core import Organism, tokens


def live_with_baselines(chats, vocab, alpha=0.5, lams=(0.5, 0.7, 0.9), bin_size=10000):
    """A newborn organism and two baselines live the same stream and are scored on the same predictions.
    counting: lam*(c@S)/sum + (1-lam)*u, S[i,j] += c_i for every term j of the next message; unigram: u.
    All keep learning (predict first, then update). Returns org and a curve of bins of bin_size predictions."""
    idx = {w: i for i, w in enumerate(vocab)}; V = len(vocab)
    org = Organism(V)
    S = np.zeros((V, V), np.float32); U = np.full(V, 0.5, np.float64)
    keys = ["organism", "unigram"] + [f"counting_{l}" for l in lams]
    cur = dict.fromkeys(keys, 0.0); cn = 0; bins = []
    month = {}
    for c in chats:
        ctx = np.zeros(V, np.float32)
        for t, _, text in c["msgs"]:
            ids = np.array(sorted(idx[w] for w in tokens(text) if w in idx), dtype=np.int64)
            if len(ids) == 0:
                continue
            if ctx.any():
                nz = np.flatnonzero(ctx); cv = ctx[nz]
                u = U / U.sum()
                cs = (cv @ S[nz]).astype(np.float64); tot = cs.sum()
                b = {"unigram": float(-np.log2(u[ids]).mean())}
                for l in lams:
                    p = l * cs[ids] / tot + (1 - l) * u[ids] if tot > 0 else u[ids]
                    b[f"counting_{l}"] = float(-np.log2(np.maximum(p, 1e-12)).mean())
                b["organism"] = org.step(ctx, ids)
                S[nz[:, None], ids[None, :]] += cv[:, None]
                for k in keys: cur[k] += b[k]
                cn += 1
                m = month.setdefault((t or "")[:7], dict.fromkeys(keys, 0.0) | {"n": 0})
                for k in keys: m[k] += b[k]
                m["n"] += 1
                if cn == bin_size:
                    bins.append({"n": cn, **{k: cur[k] / cn for k in keys}})
                    cur = dict.fromkeys(keys, 0.0); cn = 0
            U[ids] += 1
            ctx *= alpha; ctx[ids] += (1 - alpha) / len(ids); ctx /= ctx.sum(); ctx[ctx < 1e-3] = 0
    if cn:
        bins.append({"n": cn, **{k: cur[k] / cn for k in keys}})
    months = [{"month": k, "n": v["n"], **{x: v[x] / v["n"] for x in keys}} for k, v in sorted(month.items()) if v["n"]]
    return org, {"bins": bins, "months": months, "lams": list(lams), "bin_size": bin_size}


def baseline_verdict(curve):
    """The pre-registered rule (experiments/volume_cf/PREREGISTRATION.md)."""
    bins = curve["bins"]; N = sum(b["n"] for b in bins)
    def mean(key, lo, hi):        # prediction-weighted mean of key over predictions [lo, hi)
        s = w = 0.0; pos = 0
        for b in bins:
            a, z = max(lo, pos), min(hi, pos + b["n"])
            if z > a: s += b[key] * (z - a); w += z - a
            pos += b["n"]
        return s / w if w else float("nan")
    first = int(0.1 * N)
    lam = min(curve["lams"], key=lambda l: mean(f"counting_{l}", 0, first))
    ck = f"counting_{lam}"
    pos, gaps = 0, []
    for b in bins:
        if pos >= first: gaps.append({"start": pos, "n": b["n"], "gap": b["organism"] - b[ck]})
        pos += b["n"]
    first_bin = gaps[0]["gap"] if gaps else float("nan")
    last_q = mean("organism", int(0.75 * N), N) - mean(ck, int(0.75 * N), N)
    scored = mean("organism", first, N) - mean(ck, first, N)
    if first_bin < 0: verdict = "not a crossing: organism ahead from the first scored bin"
    elif last_q < 0: verdict = "pass"
    else: verdict = "kill: last quarter not below counting"
    return {"predictions": N, "lam": lam, "first_bin_gap": first_bin, "last_quarter_gap": last_q,
            "scored_gap": scored, "gaps": gaps, "verdict": verdict}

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
    two = Organism(V); G = np.zeros((V, V), np.float32)      # two senses: what was said (W) and what surprised it (G)
    two_u = Organism(V); Gu = np.zeros((V, V), np.float32)   # control: same second channel, weights uniform, not surprise
    S = np.zeros((V, V), np.float32); U = np.full(V, 0.5, np.float64)
    keys = ["organism", "unigram", "two_senses", "two_uniform"] + [f"counting_{l}" for l in lams]
    cur = dict.fromkeys(keys, 0.0); cn = 0; bins = []
    month = {}
    for c in chats:
        ctx = np.zeros(V, np.float32); sur = np.zeros(V, np.float32); suru = np.zeros(V, np.float32)
        for t, _, text in c["msgs"]:
            ids = np.array(sorted(idx[w] for w in tokens(text) if w in idx), dtype=np.int64)
            if len(ids) == 0:
                continue
            us = None
            if ctx.any():
                nz = np.flatnonzero(ctx); cv = ctx[nz]
                # two senses: one softmax over b + W^T c + G^T s, both learn from the same error
                sz = np.flatnonzero(sur); sv = sur[sz]
                z = two.b + cv @ two.W[nz] + (sv @ G[sz] if len(sz) else 0); z = z - z.max()
                p2 = np.exp(z); p2 /= p2.sum()
                b2 = float(-np.log2(np.maximum(p2[ids], 1e-12)).mean())
                y2 = np.zeros_like(p2); y2[ids] = 1.0 / len(ids); g2 = (two.eta * (y2 - p2)).astype(np.float32)
                two.W[nz] += np.outer(cv, g2); two.b += g2
                if len(sz): G[sz] += np.outer(sv, g2)
                us = -np.log2(np.maximum(p2[ids], 1e-12))            # what it failed to expect, by how much
                uz = np.flatnonzero(suru); uv = suru[uz]                # control: identical, except its trace weights terms uniformly
                z = two_u.b + cv @ two_u.W[nz] + (uv @ Gu[uz] if len(uz) else 0); z = z - z.max()
                p3 = np.exp(z); p3 /= p3.sum()
                b3 = float(-np.log2(np.maximum(p3[ids], 1e-12)).mean())
                g3 = (two_u.eta * (y2 - p3)).astype(np.float32)
                two_u.W[nz] += np.outer(cv, g3); two_u.b += g3
                if len(uz): Gu[uz] += np.outer(uv, g3)
                u = U / U.sum()
                cs = (cv @ S[nz]).astype(np.float64); tot = cs.sum()
                b = {"unigram": float(-np.log2(u[ids]).mean())}
                for l in lams:
                    p = l * cs[ids] / tot + (1 - l) * u[ids] if tot > 0 else u[ids]
                    b[f"counting_{l}"] = float(-np.log2(np.maximum(p, 1e-12)).mean())
                b["organism"] = org.step(ctx, ids)
                b["two_senses"] = b2
                b["two_uniform"] = b3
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
            if us is not None and us.sum() > 0:
                sur *= alpha; sur[ids] += (1 - alpha) * (us / us.sum()).astype(np.float32)
                sur /= sur.sum(); sur[sur < 1e-3] = 0
                suru *= alpha; suru[ids] += (1 - alpha) / len(ids)
                suru /= suru.sum(); suru[suru < 1e-3] = 0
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
    two = {}
    if "two_senses" in bins[0]:   # experiments/two_senses_cf/PREREGISTRATION.md
        ts = mean("two_senses", first, N) - mean("organism", first, N)
        tq = mean("two_senses", int(0.75 * N), N) - mean("organism", int(0.75 * N), N)
        two = {"two_senses_scored_gap": ts, "two_senses_last_quarter_gap": tq,
               "two_senses_verdict": "pass" if ts < 0 and tq < 0 else "kill"}
    if "two_uniform" in bins[0]:  # experiments/two_senses_control_cf/PREREGISTRATION.md
        cs_ = mean("two_senses", first, N) - mean("two_uniform", first, N)
        cq_ = mean("two_senses", int(0.75 * N), N) - mean("two_uniform", int(0.75 * N), N)
        two.update({"surprise_vs_uniform_scored_gap": cs_, "surprise_vs_uniform_last_quarter_gap": cq_,
                    "surprise_vs_uniform_verdict": "pass" if cs_ < 0 and cq_ < 0 else "kill"})
    return {"predictions": N, "lam": lam, "first_bin_gap": first_bin, "last_quarter_gap": last_q,
            "scored_gap": scored, "gaps": gaps, "verdict": verdict, **two}

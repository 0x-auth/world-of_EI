#!/usr/bin/env python3
"""twins: two recurrent networks, one per person, learned from a two-person chat.

Each network reads every message (both sides) in time order and keeps a hidden state.
Network "me" is trained to predict my next message; network "them" to predict theirs.
Prediction targets are behaviour, not words: who speaks next, reply delay, length,
question, emoji, warmth markers, names used, negative / positive words, sorry.

  python3 twins.py fetch conv.json                              # pull the chat from digital-history D1 (wrangler)
  python3 twins.py train conv.json --test-from 2024-10-01      # train, held-out eval vs baselines
  python3 twins.py shift conv.json --dates 2024-10-15 2024-11-29  # how far each state moves at those dates

conv.json: list of {"t": ISO time, "s": "1" (me) or "2" (them), "b": text}, oldest first.
Model saved next to the data as <conv>.twins.pt.
"""
import sys, re, json, math, argparse, datetime as D
import numpy as np, torch, torch.nn as nn

ME, THEM = "1", "2"
EMO = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF]")
P = {  # binary markers, Hinglish aware
 "q":      re.compile(r"\?"),
 "emoji":  EMO,
 "heart":  re.compile(r"❤|♥|😘|😍|🥰|\blove\b|\bluv\b|\bmiss (u|you)\b|\bjaan\b", re.I),
 "warm":   re.compile(r"\b(abhi|abs|absy|abhu|amu|amsy|baby|babu)\b", re.I),
 "formal": re.compile(r"\b(abhishek|amrita)\b", re.I),
 "neg":    re.compile(r"\b(gussa|angry|tired|anxiety|anxious|stress|headache|sad|hurt|cry|crying|block|divorce|leave me|fight|ladai|panic|depress\w*|pain|unsafe|irritat\w*)\b", re.I),
 "pos":    re.compile(r"😂|🤣|😝|😉|\b(haha+|hehe+|lol|happy|good|nice|great|yay|awww*)\b", re.I),
 "sorry":  re.compile(r"\b(sorry|sry|maaf)\b", re.I),
 "media":  re.compile(r"omitted|attached|<media", re.I),
}
BIN = list(P)
NF = 2 + len(BIN)               # continuous: log gap, log length ; then binaries
DIN = 1 + NF + 2                # who + features + hour sin/cos

def ts(s): return D.datetime.fromisoformat(s[:19])

def featurize(conv):
    X, who, T = [], [], []
    prev = None
    last = {ME: None, THEM: None}
    for m in conv:
        t = ts(m["t"]); b = m.get("b") or ""; s = m["s"]
        other = THEM if s == ME else ME
        # reply delay: minutes since the other person's last message (capped at 30 days)
        ref = last[other] or prev or t
        gap = min(max((t - ref).total_seconds() / 60, 0), 43200)
        f = [math.log1p(gap) / 10.6, math.log1p(len(b)) / 7.0] + [1.0 if P[k].search(b) else 0.0 for k in BIN]
        h = (t.hour + t.minute / 60) / 24 * 2 * math.pi
        X.append([1.0 if s == THEM else 0.0] + f + [math.sin(h), math.cos(h)])
        who.append(1 if s == THEM else 0); T.append(t)
        last[s] = t; prev = t
    return np.array(X, np.float32), np.array(who), T

class Twin(nn.Module):
    def __init__(s, H=48):
        super().__init__()
        s.gru = nn.GRU(DIN, H, batch_first=True)
        s.turn = nn.Linear(H, 1)        # is the next message mine?
        s.cont = nn.Linear(H, 2)        # my next: log delay, log length
        s.bin = nn.Linear(H, len(BIN))  # my next: markers
    def forward(s, x, h=None):
        o, h = s.gru(x, h)
        return o, h, s.turn(o).squeeze(-1), s.cont(o), s.bin(o)

def losses(net, X, who, owner, idx, h0=None, train=False, opt=None, chunk=512):
    """Run net over X[idx[0]:idx[1]]; target at step i is message i+1."""
    a, b = idx
    h = h0; tot = {"turn": 0.0, "cont": 0.0, "bin": 0.0}; n_t = n_o = 0
    states = []
    for c in range(a, b - 1, chunk):
        e = min(c + chunk, b - 1)
        x = torch.from_numpy(X[c:e]).unsqueeze(0)
        o, h, pt, pc, pb = net(x, h)
        nxt = torch.from_numpy(X[c + 1:e + 1])
        mine = torch.from_numpy((who[c + 1:e + 1] == owner).astype(np.float32))
        lt = nn.functional.binary_cross_entropy_with_logits(pt[0], mine, reduction="sum")
        m = mine.bool()
        if m.any():
            lc = ((pc[0][m] - nxt[m][:, 1:3]) ** 2).sum()
            lb = nn.functional.binary_cross_entropy_with_logits(pb[0][m], nxt[m][:, 3:3 + len(BIN)], reduction="sum")
        else:
            lc = lb = torch.zeros(())
        if train:
            opt.zero_grad(); (lt / len(mine) + (lc + lb) / max(1, int(m.sum()))).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        h = h.detach()
        tot["turn"] += lt.item(); tot["cont"] += lc.item(); tot["bin"] += lb.item()
        n_t += len(mine); n_o += int(m.sum())
        states.append(o[0].detach().numpy())
    return {"turn": tot["turn"] / n_t, "cont": tot["cont"] / max(1, n_o), "bin": tot["bin"] / max(1, n_o)}, h, np.concatenate(states)

def baselines(X, who, owner, a, b, train_end):
    """Persistence (owner's previous message) and training-mean baselines, same losses."""
    def bce(p, y): p = np.clip(p, 1e-4, 1 - 1e-4); return -(y * np.log(p) + (1 - y) * np.log(1 - p))
    tr = X[:train_end][who[:train_end] == owner]
    mu_c = tr[:, 1:3].mean(0); mu_b = tr[:, 3:3 + len(BIN)].mean(0)
    p_turn = (who[1:train_end] == owner).mean()
    # turn baseline: "same speaker continues" rate, learned on train
    same = (who[1:train_end] == who[:train_end - 1]).mean()
    out = {"mean": [0, 0, 0], "persist": [0, 0, 0]}; n_t = n_o = 0
    lastmine = None
    for i in range(a, b - 1):
        y_turn = 1.0 if who[i + 1] == owner else 0.0
        out["mean"][0] += bce(p_turn, y_turn)
        p_same = same if who[i] == owner else 1 - same
        out["persist"][0] += bce(p_same, y_turn)
        if who[i] == owner: lastmine = X[i]
        n_t += 1
        if who[i + 1] == owner:
            y = X[i + 1]; n_o += 1
            out["mean"][1] += ((mu_c - y[1:3]) ** 2).sum(); out["mean"][2] += bce(mu_b, y[3:3 + len(BIN)]).sum()
            pc = lastmine[1:3] if lastmine is not None else mu_c
            pb = np.clip(lastmine[3:3 + len(BIN)] * 0.6 + 0.2, 0, 1) if lastmine is not None else mu_b
            out["persist"][1] += ((pc - y[1:3]) ** 2).sum(); out["persist"][2] += bce(pb, y[3:3 + len(BIN)]).sum()
    return {k: {"turn": float(v[0]) / n_t, "cont": float(v[1]) / max(1, n_o), "bin": float(v[2]) / max(1, n_o)} for k, v in out.items()}

def first_index(T, day):
    d = D.datetime.fromisoformat(day)
    return next((i for i, t in enumerate(T) if t >= d), len(T))

def cmd_train(a):
    conv = json.load(open(a.conv)); X, who, T = featurize(conv)
    cut = first_index(T, a.test_from); N = len(X)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    res = {"n": N, "train": [0, cut], "test": [cut, N], "test_from": a.test_from}
    nets = {}
    for name, owner in (("me", 0), ("them", 1)):
        net = Twin(a.hidden); opt = torch.optim.Adam(net.parameters(), lr=a.lr)
        for ep in range(a.epochs):
            tr, _, _ = losses(net, X, who, owner, (0, cut), train=True, opt=opt)
            print(f"{name} epoch {ep+1}: turn {tr['turn']:.3f} cont {tr['cont']:.3f} bin {tr['bin']:.3f}", flush=True)
        with torch.no_grad():
            _, h, _ = losses(net, X, who, owner, (0, cut))
            te, _, _ = losses(net, X, who, owner, (cut, N), h0=h)
        bl = baselines(X, who, owner, cut, N, cut)
        res[name] = {"net": te, **bl}
        nets[name] = net.state_dict()
        print(name, "TEST net", {k: round(v, 3) for k, v in te.items()}, "| mean", {k: round(v, 3) for k, v in bl["mean"].items()},
              "| persist", {k: round(v, 3) for k, v in bl["persist"].items()}, flush=True)
    torch.save({"nets": nets, "hidden": a.hidden, "cut": cut}, a.conv + ".twins.pt")
    json.dump(res, open(a.conv + ".twins.eval.json", "w"), indent=1)

def cmd_shift(a):
    conv = json.load(open(a.conv)); X, who, T = featurize(conv)
    ck = torch.load(a.conv + ".twins.pt"); N = len(X)
    days = np.array([(t.date() - T[0].date()).days for t in T])
    out = {}
    for name, owner in (("me", 0), ("them", 1)):
        net = Twin(ck["hidden"]); net.load_state_dict(ck["nets"][name])
        with torch.no_grad(): _, _, S = losses(net, X, who, owner, (0, N))
        S = np.vstack([S, S[-1:]])
        out[name] = window_shift(S, days, T, a.dates, a.window)
    out["raw_input"] = window_shift(X, days, T, a.dates, a.window)   # control: no network, just the messages
    json.dump(out, open(a.conv + ".twins.shift.json", "w"), indent=1)
    for k, v in out.items():
        print(k, {d: f"shift {r['shift']:.3f} pct {r['percentile']:.1f} (n {r['n_before']}/{r['n_after']})" for d, r in v["dates"].items()})

def window_shift(S, days, T, dates, w):
    """shift(d) = distance between mean state over [d-w, d) and [d, d+w), by calendar day.
    Percentile against every day of the history that has >=5 messages on both sides."""
    t0 = T[0].date(); maxd = days[-1]
    def at(d):
        bm = (days >= d - w) & (days < d); am = (days >= d) & (days < d + w)
        if bm.sum() < 5 or am.sum() < 5: return None, int(bm.sum()), int(am.sum())
        return float(np.linalg.norm(S[am].mean(0) - S[bm].mean(0))), int(bm.sum()), int(am.sum())
    allv = [v for d in range(w, maxd - w) for v in [at(d)[0]] if v is not None]
    allv = np.array(allv); res = {"dates": {}, "all_median": float(np.median(allv)), "all_p95": float(np.percentile(allv, 95))}
    for ds in dates:
        d = (D.date.fromisoformat(ds) - t0).days
        v, nb, na = at(d)
        res["dates"][ds] = {"shift": v if v is not None else float("nan"), "n_before": nb, "n_after": na,
                            "percentile": float((allv < v).mean() * 100) if v is not None else float("nan")}
    return res

def cmd_fetch(a):
    """Pull one WhatsApp conversation from the digital-history D1 via wrangler (must be logged in)."""
    import subprocess
    rows = []
    for y in range(2008, D.date.today().year + 1):
        q = (f"SELECT sent_at t, substr(sender_id,36,1) s, body_text b FROM messages WHERE conversation_id='{a.conversation}' "
             f"AND sent_at >= '{y}-01-01' AND sent_at < '{y+1}-01-01' ORDER BY sent_at, rowid")
        r = subprocess.run(["npx", "wrangler", "d1", "execute", "digital-history", "--remote", "--json", "--command", q],
                           capture_output=True, text=True)
        if r.returncode: sys.exit(r.stderr[-2000:])
        got = json.loads(r.stdout)[0]["results"]; rows += got
        print(y, len(got), flush=True)
    json.dump(rows, open(a.out, "w")); print("wrote", a.out, len(rows))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("fetch"); f.add_argument("out"); f.add_argument("--conversation", default="60956b9c-5bce-51b4-b395-e137d409181d")
    t = sp.add_parser("train"); t.add_argument("conv"); t.add_argument("--test-from", default="2024-10-01")
    t.add_argument("--epochs", type=int, default=8); t.add_argument("--hidden", type=int, default=48)
    t.add_argument("--lr", type=float, default=3e-3); t.add_argument("--seed", type=int, default=0)
    s = sp.add_parser("shift"); s.add_argument("conv"); s.add_argument("--dates", nargs="+", default=["2024-10-15", "2024-11-29"])
    s.add_argument("--window", type=int, default=21)
    a = ap.parse_args(); {"fetch": cmd_fetch, "train": cmd_train, "shift": cmd_shift}[a.cmd](a)

"""Demo on a real corpus: train IBM Model 3 two ways and compare (Knight workbook §28-33). Same method as demo.py,
but t is stored only for word pairs that occur together, and the work is split over several CPUs.

  A  Model 3 alone: uniform t, n, d, p; EM counts over ALL (l+1)^m alignments of every pair.
  B  The §33 plan: Model 1 EM (factored, §31) -> Model 1 best alignment (§32) -> hill climbing with Model 3
     -> counts only over the neighborhood of the peak(s).  B1 = one climb; B2 = one climb + pegging.

Measured: PP (each method's own Model 3, P(f|e) summed exactly over all alignments, only to measure),
scored (alignments the training step scored), cpu (CPU seconds of training summed over all workers = time on 1 CPU),
wall (seconds on the clock with the workers).

  python3 demo_big.py --corpus tatoeba_pairs.json --workers 10   -> results_tatoeba.json
  python3 demo_big.py --toy --workers 2                          -> results_toy_check.json (must match demo.py)
"""
import argparse
import itertools
import json
import math
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).parent
MAXF = 3
ITERS_A, ITERS_M1, ITERS_M3 = 10, 5, 5
WATCH = ["not", "i", "you", "is", "the", "cat"]

PAIRS, GOLD, FVOC_N, P = [], None, 0, None


# ------------------------------------------------------------------ parameters (t only for co-occurring words)
def uniform(cooc):
    return {"t": {k: 1 / FVOC_N for k in cooc}, "n": {}, "d": {}, "p1": 0.5}


def nget(P, phi, e):
    v = P["n"].get((phi, e))
    return 1 / (MAXF + 1) if v is None and not P.get("n_trained") else (v or 0.0)


def dget(P, j, i, l, m):
    v = P["d"].get((j, i, l, m))
    return 1 / m if v is None else v       # unseen = uniform (as in demo.py)


def score(P, e, f, a):
    l, m = len(e) - 1, len(f)
    phi = [0] * (l + 1)
    for i in a:
        phi[i] += 1
    p0n = m - 2 * phi[0]
    if p0n < 0 or max(phi[1:], default=0) > MAXF:
        return 0.0
    s = math.comb(m - phi[0], phi[0]) * (1 - P["p1"]) ** p0n * P["p1"] ** phi[0]
    for i in range(1, l + 1):
        s *= math.factorial(phi[i]) * nget(P, phi[i], e[i])
        if s == 0:
            return 0.0
    t = P["t"]
    for j, i in enumerate(a):
        s *= t.get((f[j], e[i]), 0.0)
        if i:
            s *= dget(P, j + 1, i, l, m)
        if s == 0:
            return 0.0
    return s


def add_counts(c, e, f, a, w):
    tc, nc, dc, pc = c
    l, m = len(e) - 1, len(f)
    phi = [0] * (l + 1)
    for j, i in enumerate(a):
        phi[i] += 1
        tc[f[j], e[i]] += w
        if i:
            dc[j + 1, i, l, m] += w
    for i in range(1, l + 1):
        nc[phi[i], e[i]] += w
    pc[0] += w * (m - 2 * phi[0])
    pc[1] += w * phi[0]


def new_counts():
    return [defaultdict(float), defaultdict(float), defaultdict(float), [0.0, 0.0]]


def merge(into, c):
    for k in range(3):
        for key, v in c[k].items():
            into[k][key] += v
    into[3][0] += c[3][0]
    into[3][1] += c[3][1]


def m_step(c, cooc):
    tc, nc, dc, pc = c
    te, ne, dz = defaultdict(float), defaultdict(float), defaultdict(float)
    for (f, e), v in tc.items():
        te[e] += v
    for (phi, e), v in nc.items():
        ne[e] += v
    for (j, i, l, m), v in dc.items():
        dz[i, l, m] += v
    t = {k: (tc.get(k, 0.0) / te[k[1]] if te[k[1]] else 1 / FVOC_N) for k in cooc}
    return {"t": t, "n": {k: v / ne[k[1]] for k, v in nc.items()}, "d": {k: v / dz[k[1:]] for k, v in dc.items()},
            "p1": pc[1] / (pc[0] + pc[1]) if pc[0] + pc[1] else 0.5, "n_trained": True, "d_trained": True}


# ------------------------------------------------------------------ worker jobs (each gets a list of pair indices)
def _init(params):
    global P
    P = params


def job_all(idx):                       # A: E step over all alignments
    t0, c, scored = time.process_time(), new_counts(), 0
    for k in idx:
        e, f = PAIRS[k]
        als = list(itertools.product(range(len(e)), repeat=len(f)))
        sc = [score(P, e, f, a) for a in als]
        scored += len(als)
        Z = sum(sc)
        if Z:
            for a, s in zip(als, sc):
                if s:
                    add_counts(c, e, f, a, s / Z)
    return c, scored, time.process_time() - t0


def job_eval(idx):                      # exact P(f|e) and best alignment, for measuring only
    logp, best, zero = 0.0, {}, 0
    model1 = P.get("model1")
    for k in idx:
        e, f = PAIRS[k]
        tot, top, arg = 0.0, -1.0, None
        for a in itertools.product(range(len(e)), repeat=len(f)):
            if model1:
                s = 1 / len(e) ** len(f)
                for j, i in enumerate(a):
                    s *= P["t"].get((f[j], e[i]), 0.0)
            else:
                s = score(P, e, f, a)
            tot += s
            if s > top:
                top, arg = s, a
        if tot > 0:
            logp += math.log2(tot)
        else:
            zero += 1
        best[k] = arg
    return logp, best, zero


def neighbors(a, l, peg=None):
    m = len(a)
    for j in range(m):
        if j == peg:
            continue
        for i in range(l + 1):
            if i != a[j]:
                yield a[:j] + (i,) + a[j + 1:]
    for j in range(m):
        for k in range(j + 1, m):
            if a[j] != a[k] and peg not in (j, k):
                b = list(a)
                b[j], b[k] = b[k], b[j]
                yield tuple(b)


def climb(e, f, a, cache, peg=None):
    l = len(e) - 1

    def s(x):
        if x not in cache:
            cache[x] = score(P, e, f, x)
        return cache[x]
    cur = s(a)
    while True:
        best, bs = None, cur
        for b in neighbors(a, l, peg):
            v = s(b)
            if v > bs:
                best, bs = b, v
        if best is None:
            return a
        a, cur = best, bs


def job_hill(arg):                      # B: hill climbing + neighborhood counts
    idx, peg = arg
    t0, c, scored, npk, nsub = time.process_time(), new_counts(), 0, 0, 0
    t = P["t"]
    for k in idx:
        e, f = PAIRS[k]
        l, m, cache = len(e) - 1, len(f), {}
        start = tuple(max(range(l + 1), key=lambda i: t.get((fj, e[i]), 0.0)) for fj in f)   # §32
        peaks = {climb(e, f, start, cache)}
        if peg:
            for j in range(m):
                for i in range(l + 1):
                    peaks.add(climb(e, f, start[:j] + (i,) + start[j + 1:], cache, peg=j))
        subset = set()
        for pk in peaks:
            subset.add(pk)
            subset.update(neighbors(pk, l))
        for x in subset:
            if x not in cache:
                cache[x] = score(P, e, f, x)
        scored += len(cache)
        npk += len(peaks)
        nsub += len(subset)
        Z = sum(cache[x] for x in subset)
        if Z:
            for x in subset:
                if cache[x]:
                    add_counts(c, e, f, x, cache[x] / Z)
    return c, scored, npk, nsub, time.process_time() - t0


# ------------------------------------------------------------------ driver
def chunks(n_jobs):
    cost = sorted(range(len(PAIRS)), key=lambda k: -len(PAIRS[k][0]) ** len(PAIRS[k][1]))
    out, load = [[] for _ in range(n_jobs)], [0] * n_jobs
    for k in cost:                      # biggest first, always to the lightest chunk
        b = load.index(min(load))
        out[b].append(k)
        load[b] += len(PAIRS[k][0]) ** len(PAIRS[k][1])
    return [c for c in out if c]


def run_pool(fn, params, args, workers):
    with Pool(workers, initializer=_init, initargs=(params,)) as pool:
        return pool.map(fn, args)


SKIP_EVAL = False
LAST_BEST = None


def evaluate(params, parts, workers):
    if SKIP_EVAL:
        return {"pp": float("nan")}
    res = run_pool(job_eval, params, parts, workers)
    logp = sum(r[0] for r in res)
    best = {}
    for r in res:
        best.update(r[1])
    out = {"pp": 2 ** (-logp / N_WORDS), "zero_prob_pairs": sum(r[2] for r in res)}
    global LAST_BEST
    LAST_BEST = [list(best[k]) if best.get(k) is not None else None for k in range(len(PAIRS))]
    if GOLD:
        right = sum(1 for k, g in enumerate(GOLD) for j, i in enumerate(best[k]) if i == g[j])
        out["acc"] = right / N_WORDS
        out["viterbi"] = [list(best[k]) for k in range(len(PAIRS))]
    return out


def watch(params):
    out = {}
    for ew in WATCH:
        cand = sorted(((v, f) for (f, e), v in params["t"].items() if e == ew), reverse=True)[:3]
        if cand:
            out[ew] = [[f, round(v, 3)] for v, f in cand]
    return out


def model1_iter(params):
    tc = defaultdict(float)
    t, ops = params["t"], 0
    for e, f in PAIRS:
        for fj in f:
            z = sum(t[fj, ei] for ei in e)
            ops += len(e)
            for ei in e:
                tc[fj, ei] += t[fj, ei] / z
    te = defaultdict(float)
    for (fw, ew), v in tc.items():
        te[ew] += v
    return {**params, "t": {k: tc[k] / te[k[1]] for k in t}}, ops


def main():
    global PAIRS, GOLD, N_WORDS, FVOC_N, SKIP_EVAL
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="tatoeba_pairs.json")
    ap.add_argument("--toy", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default=None)
    ap.add_argument("--save-params", default=None, help="also write each run's final t, n, d, p1 here")
    ap.add_argument("--skip-eval", action="store_true", help="no perplexity measuring (training only)")
    ap.add_argument("--converge", action="store_true", help="Model 3 rounds until PP improves by less than --tol (relative), at most --cap rounds")
    ap.add_argument("--tol", type=float, default=0.001)
    ap.add_argument("--cap", type=int, default=50)
    ap.add_argument("--snaps", default=None, help="folder: write every run's parameters after every round (<run>_<round>.json)")
    ap.add_argument("--m1", action="store_true", help="also run M1 = Model 1 alone (same stop rule)")
    a = ap.parse_args()
    SKIP_EVAL = a.skip_eval
    saved = {}
    if a.toy:
        import demo
        PAIRS = [(e, f) for e, f, _ in demo.PAIRS]
        GOLD = [g for _, _, g in demo.PAIRS]
        meta = {"corpus": "toy (demo.py)"}
        out_path = HERE / (a.out or "results_toy_check.json")
    else:
        d = json.loads((HERE / a.corpus).read_text())
        PAIRS = [(["NULL"] + p["e"], p["f"]) for p in d["pairs"]]
        meta = {"corpus": d["source"], "rules": d["rules"], "n_pairs": len(PAIRS)}
        out_path = HERE / (a.out or "results_tatoeba.json")
    N_WORDS = sum(len(f) for _, f in PAIRS)
    FVOC_N = len({w for _, f in PAIRS for w in f})
    cooc = sorted({(fw, ew) for e, f in PAIRS for fw in f for ew in e})
    parts = chunks(max(1, a.workers) * 8)
    W = a.workers
    print(f"{len(PAIRS)} pairs, {N_WORDS} French words, {len(cooc)} t entries, "
          f"{sum(len(e) ** len(f) for e, f in PAIRS):,} alignments per full pass, {W} workers", flush=True)
    res = {**meta, "n_words": N_WORDS, "workers": W, "t_entries": len(cooc),
           "all_alignments_per_iter": sum(len(e) ** len(f) for e, f in PAIRS)}

    def log(tag, r):
        print(f'{tag:3} {r["phase"]:8} it{r["it"]:>2}  PP {r["pp"]:9.3f}  scored {r.get("scored", 0):>11,}  '
              f'cpu {r.get("cpu", 0):8.1f}s  wall {r.get("wall", 0):7.1f}s' + (f'  acc {r["acc"]:.2f}' if "acc" in r else ""), flush=True)

    res["stop_rule"] = {"tol": a.tol, "cap": a.cap} if a.converge else None
    fw = sorted({f for f, _ in cooc})
    ew = sorted({e for _, e in cooc})
    fi, ei = {w: k for k, w in enumerate(fw)}, {w: k for k, w in enumerate(ew)}

    def compact(prm, model1=False, floor=1e-9):    # word lists live in index.json; [f index, e index, value]
        out = {"t": [[fi[f], ei[e], float(f"{v:.6g}")] for (f, e), v in prm["t"].items() if v > floor]}
        if model1:
            out["model"] = 1
            return out
        out.update({"model": 3, "n": [[ei[e], phi, float(f"{v:.6g}")] for (phi, e), v in prm["n"].items() if v > floor],
                    "d": [[j, i, l, m, float(f"{v:.6g}")] for (j, i, l, m), v in prm["d"].items() if v > floor],
                    "p1": prm["p1"]})
        return out

    snaps = (HERE / a.snaps) if a.snaps else None
    if snaps:
        snaps.mkdir(exist_ok=True)
        (snaps / "index.json").write_text(json.dumps({"fvocab": fw, "evocab": ew, "maxf": MAXF}, ensure_ascii=False, separators=(",", ":")))

    def snap(tag, it, prm, model1=False):
        if snaps:
            (snaps / f"{tag}_{it}.json").write_text(json.dumps(compact(prm, model1), separators=(",", ":")))
            if LAST_BEST is not None:   # best alignment of every pair after this round, in corpus order
                (snaps / f"{tag}_{it}_best_alignments.json").write_text(json.dumps(LAST_BEST, separators=(",", ":")))


    def more(L, first, fixed):      # keep going? fixed count, or until PP stops improving
        k = len(L) - first          # Model 3 rounds done so far
        if not a.converge:
            return k < fixed
        if k >= a.cap:
            return False
        if k < 2:
            return True
        prev, cur = L[-2]["pp"], L[-1]["pp"]
        return (prev - cur) / prev >= a.tol

    # M1: Model 1 alone
    if a.m1:
        params, L, it = uniform(cooc), [], 0
        while more(L, 0, ITERS_A):
            it += 1
            w0, c0 = time.time(), time.process_time()
            params, ops = model1_iter(params)
            r = {"it": it, "phase": "Model 1", "scored": ops, "cpu": time.process_time() - c0, "wall": time.time() - w0}
            r.update(evaluate({**params, "model1": True}, parts, W))
            r["watch"] = watch(params)
            L.append(r)
            log("M1", r)
            snap("M1", it, params, True)
        res["M1"] = L
        saved["M1"] = {**params, "model1": True}

    # A
    params, L = uniform(cooc), []
    it = 0
    while more(L, 0, ITERS_A):
        it += 1
        w0 = time.time()
        out = run_pool(job_all, params, parts, W)
        c = new_counts()
        for r in out:
            merge(c, r[0])
        params = m_step(c, cooc)
        r = {"it": it, "phase": "Model 3", "scored": sum(x[1] for x in out), "cpu": sum(x[2] for x in out), "wall": time.time() - w0}
        r.update(evaluate(params, parts, W))
        r["watch"] = watch(params)
        L.append(r)
        log("A", r)
        snap("A", it, params)
    res["A"] = L
    saved["A"] = params

    # B1, B2
    for tag, peg in (("B1", False), ("B2", True)):
        params, L = uniform(cooc), []
        for it in range(1, ITERS_M1 + 1):
            w0, c0 = time.time(), time.process_time()
            params, ops = model1_iter(params)
            r = {"it": it, "phase": "Model 1", "scored": ops, "cpu": time.process_time() - c0, "wall": time.time() - w0}
            r.update(evaluate({**params, "model1": True}, parts, W))
            r["watch"] = watch(params)
            L.append(r)
            log(tag, r)
            snap(tag, it, params, True)
        params = {**uniform(cooc), "t": params["t"]}
        it = ITERS_M1
        while more(L, ITERS_M1, ITERS_M3):
            it += 1
            w0 = time.time()
            out = run_pool(job_hill, params, [(p, peg) for p in parts], W)
            c = new_counts()
            for x in out:
                merge(c, x[0])
            params = m_step(c, cooc)
            r = {"it": it, "phase": "Model 3", "scored": sum(x[1] for x in out), "peaks": sum(x[2] for x in out),
                 "subset": sum(x[3] for x in out), "cpu": sum(x[4] for x in out), "wall": time.time() - w0}
            r.update(evaluate(params, parts, W))
            r["watch"] = watch(params)
            L.append(r)
            log(tag, r)
            snap(tag, it, params)
        res[tag] = L
        saved[tag] = params
    if not SKIP_EVAL:
        out_path.write_text(json.dumps(res, ensure_ascii=False, indent=1))
        print("wrote", out_path.name)
    if a.save_params:   # compact: word lists + [f index, e index, value]
        dump = {"fvocab": fw, "evocab": ew, "maxf": MAXF, "runs": {}}
        for tag, prm in saved.items():
            dump["runs"][tag] = compact(prm, prm.get("model1", False))
        (HERE / a.save_params).write_text(json.dumps(dump, ensure_ascii=False, separators=(",", ":")))
        print("wrote", a.save_params)


if __name__ == "__main__":
    main()

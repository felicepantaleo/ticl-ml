"""Electrons and photons of the full RECO for several settings on the same events (trees egProbe/obj and egProbe/gun).
usage: eg_ab.py <setting,...> <pdg 11|22> <task dir> ; the first setting is the reference.
Truth: a prompt signal electron (with everything that it radiates) or photon, 1.6 < |eta| < 2.9, with > 50% of its energy deposited in HGCAL.
Efficiency: one object holds > 50% of the deposit of the particle and the particle is the largest one in the object.
Response: object energy / generated energy, median and half of the 16-84% range over the median, of the found particles.
Other objects: per event, with pT > 10 GeV, 1.6 < |eta| < 2.9, whose largest deposit is not from a prompt particle.
Errors: 300 bootstrap toys of the events, the same events for every setting."""
import glob
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import uproot

LEGS, PDG, DIR = sys.argv[1].split(","), int(sys.argv[2]), sys.argv[3]
BINS = [(5, 10), (10, 20), (20, 40), (40, 1e4), (10, 1e4)]
KINDS = {"supercluster": 0, "photon": 1, "GsfElectron": 2, "TICL candidate": 3}


def ids(a):
    return a["lumi"].astype(np.int64) * 2**40 + a["event"].astype(np.int64)


def read(name):
    """Per setting: truth rows (event, pt, then per kind: found, response) and fake counts (event, kind)."""
    out, ref = {}, None
    for leg in LEGS:
        f = uproot.open(f"{DIR}/{leg}/{name}")
        ev = np.sort(ids(f["pfObjectNtuplizer/Events"].arrays(["lumi", "event"], library="np")))
        g = f["egProbe/gun"].arrays(library="np")
        o = f["egProbe/obj"].arrays(["lumi", "event", "kind", "coll", "pt", "eta", "e", "domKey", "domDep", "domTot"], library="np")
        ge, oe = np.searchsorted(ev, ids(g)), np.searchsorted(ev, ids(o))
        order = np.lexsort((g["key"], ge))
        g, ge = {k: v[order] for k, v in g.items()}, ge[order]
        same = np.column_stack([ge, g["key"], np.round(g["pt"], 3), np.round(g["dep"], 2)])
        ref = same if ref is None else ref
        assert same.shape == ref.shape and np.allclose(same, ref, rtol=1e-3, atol=.05), f"refused: the truth of {name} differs in {leg}"
        keep = (np.abs(g["pdg"]) == PDG) & (np.abs(g["eta"]) > 1.6) & (np.abs(g["eta"]) < 2.9) & (g["dep"] > .5 * g["e"]) & (g["key"] >= 0)
        prompt = set(zip(ge[g["key"] >= 0], g["key"][g["key"] >= 0]))
        isPrompt = np.array([(a, b) in prompt for a, b in zip(oe, o["domKey"])], bool)
        rows = np.full((keep.sum(), 2 + 2 * len(KINDS)), np.nan)
        rows[:, 0], rows[:, 1] = ge[keep], g["pt"][keep]
        good = isPrompt & (o["domDep"] > .5 * o["domTot"]) & ~((o["kind"] == 0) & (o["coll"] != 0))
        for j, k in enumerate(KINDS.values()):
            best = {}
            for i in np.flatnonzero(good & (o["kind"] == k)):
                key = (oe[i], o["domKey"][i])
                if key not in best or o["domDep"][i] > o["domDep"][best[key]]:
                    best[key] = i
            for r, (a, b, en) in enumerate(zip(ge[keep], g["key"][keep], g["e"][keep])):
                i = best.get((a, b))
                rows[r, 2 + 2 * j] = i is not None
                if i is not None:
                    rows[r, 3 + 2 * j] = o["e"][i] / en
        fake = ~isPrompt & (o["pt"] > 10) & (np.abs(o["eta"]) > 1.6) & (np.abs(o["eta"]) < 2.9) & ~((o["kind"] == 0) & (o["coll"] != 0))
        out[leg] = (rows, np.column_stack([[np.bincount(oe[fake & (o["kind"] == k)], minlength=len(ev)) for k in KINDS.values()]]).T.reshape(len(ev), -1))
    return out


def width(x):
    q = np.percentile(x, [16, 50, 84])
    return (q[2] - q[0]) / 2 / q[1]


def main():
    names = sorted(set.intersection(*[{f.rsplit("/", 1)[1] for f in glob.glob(f"{DIR}/{leg}/*.root")} for leg in LEGS]))
    with ProcessPoolExecutor(32) as pool:
        parts = list(pool.map(read, names))
    D, n = {}, 0
    for leg in LEGS:
        rows, fakes, n = [], [], 0
        for p in parts:
            r = p[leg][0].copy()
            r[:, 0] += n
            n += len(p[leg][1])
            rows.append(r)
            fakes.append(p[leg][1])
        D[leg] = (np.concatenate(rows), np.concatenate(fakes))
    rng = np.random.default_rng(7)
    W = rng.multinomial(n, np.ones(n) / n, size=300)
    R = D[LEGS[0]][0]
    print(f"{DIR.rstrip('/').rsplit('/', 1)[1]}: {len(names)} files, {n} events, {len(R)} truth particles; difference to {LEGS[0]} (response and width: ratio)")
    print(f"{'':44s}" + "".join(f"{x:>18s}" for x in LEGS))

    def show(label, f, diff):
        base = f(LEGS[0], None)
        tb = np.array([f(LEGS[0], w) for w in W])
        line = f"{label:34s} {base:8.4f} "
        for leg in LEGS[1:]:
            v = f(leg, None)
            t = np.array([f(leg, w) for w in W])
            d, s = (v - base, np.nanstd(t - tb)) if diff else (v / base, np.nanstd(t / tb))
            line += f"   {d:+7.4f}+-{s:.4f}{'*' if abs(d - (0 if diff else 1)) > 2 * s else ' '}" if diff else f"   {d:7.4f}+-{s:.4f}{'*' if abs(d - 1) > 2 * s else ' '}"
        print(line)

    for j, kind in enumerate(KINDS):
        for lo, hi in BINS:
            m = (R[:, 1] >= lo) & (R[:, 1] < hi)
            if m.sum() < 50:
                continue
            e = R[m, 0].astype(int)
            b = f"{kind:15s} pT {lo}-{int(hi) if hi < 1e4 else 'inf'}"
            show(f"{b} n {m.sum():5d} eff", lambda leg, w: np.average(D[leg][0][m, 2 + 2 * j], weights=None if w is None else w[e] + 1e-12), True)
            if lo >= 10:
                def resp(leg, w, g):
                    x = D[leg][0][m, 3 + 2 * j]
                    ok = np.isfinite(x)
                    return g(x[ok] if w is None else np.repeat(x[ok], w[e[ok]]))
                if np.isfinite(D[LEGS[0]][0][m, 3 + 2 * j]).sum() > 50:
                    show(f"{b} response", lambda leg, w: resp(leg, w, np.median), False)
                    show(f"{b} width", lambda leg, w: resp(leg, w, width), False)
        show(f"{kind:15s} not prompt, per event", lambda leg, w: np.average(D[leg][1][:, j], weights=w), True)


if __name__ == "__main__":
    main()

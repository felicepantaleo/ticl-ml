"""TICL candidates with pT > 10 GeV, 1.6 < |eta| < 2.9, per event, not from a prompt particle: split by the type of the candidate and of the dominant truth particle.
usage: eg_candtype.py <settings> <task dir>..."""
import sys
import glob
import collections
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import uproot
L = sys.argv[1].split(",")


def read(a):
    d, l, n = a
    f = uproot.open(f"{d}/{l}/{n}")
    g = f["egProbe/gun"].arrays(["lumi", "event", "key"], library="np")
    o = f["egProbe/obj"].arrays(["lumi", "event", "kind", "pt", "eta", "domKey", "domPdg", "domDep", "domTot", "dep", "x"], library="np")
    def i(q): return q["lumi"].astype(np.int64) * 2**40 + q["event"].astype(np.int64)
    k = g["key"] >= 0
    pr = set(zip(i(g)[k], g["key"][k]))
    m = (o["kind"] == 3) & (o["pt"] > 10) & (np.abs(o["eta"]) > 1.6) & (np.abs(o["eta"]) < 2.9)
    np_ = np.array([(a, b) not in pr for a, b in zip(i(o), o["domKey"])])
    m &= np_
    x = np.stack(o["x"][m])[:, 0] if m.any() else np.zeros(0)
    c = collections.Counter()
    for p, q, w in zip(np.abs(x).astype(int), np.abs(o["domPdg"][m]).astype(int), (o["domDep"] / np.maximum(o["dep"], 1e-9))[m]):
        c[("type", {22: "photon", 11: "electron", 13: "muon", 130: "neutral hadron", 211: "charged hadron"}.get(p, str(p)))] += 1
        if p == 130:
            t = "neutral hadron" if q in (
                130, 310, 2112, 3122, 3322) else "photon" if q == 22 else "charged hadron" if q in (
                211, 321, 2212, 3112, 3222, 3312, 3334) else "other"
            c[("neutral hadron candidate, main truth", t)] += 1
            c[("neutral hadron candidate, purity > 50%", t)] += w > .5
        if p in (22, 11):
            c[("photon or electron candidate, main truth", {22: "photon", 11: "electron", 111: "pi0"}.get(q, "hadron or other"))] += 1
    return c, f["pfObjectNtuplizer/Events"].num_entries


if __name__ == "__main__":
    with ProcessPoolExecutor(16) as ex:
        for d in sys.argv[2:]:
            ns = sorted(x.rsplit("/", 1)[1] for x in glob.glob(f"{d}/{L[0]}/*.root"))
            R = {}
            for l in L:
                r = list(ex.map(read, [(d, l, n) for n in ns]))
                R[l] = (sum((x[0] for x in r), collections.Counter()), sum(x[1] for x in r))
            print(d.rsplit("/", 1)[1], "events", R[L[0]][1], L)
            for k in sorted(set().union(*[R[l][0] for l in L])):
                print(f"  {k[0]:42s} {k[1]:16s}", "  ".join(f"{R[l][0][k] / R[l][1]:.4f}" for l in L))

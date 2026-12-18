"""Neutral hadron candidates (pT > 10 GeV, 1.6 < |eta| < 2.9) whose main truth particle is a charged hadron: per event, with and without a charged candidate on the same truth particle.
usage: eg_double.py <settings> <task dir>..."""
import sys
import glob
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import uproot
L = sys.argv[1].split(",")
CH = (211, 321, 2212, 3112, 3222, 3312, 3334)


def read(a):
    d, l, n = a
    f = uproot.open(f"{d}/{l}/{n}")
    o = f["egProbe/obj"].arrays(["lumi", "event", "kind", "pt", "eta", "e", "domKey", "domPdg",
                                "domDep", "domTot", "domE", "domSignal", "x"], library="np")
    k = o["kind"] == 3
    o = {q: v[k] for q, v in o.items()}
    x = np.stack(o["x"])
    ev = o["lumi"].astype(np.int64) * 2**40 + o["event"].astype(np.int64)
    q = np.abs(x[:, 1]) > 0
    tr = {}
    for e, b, en in zip(ev[q], o["domKey"][q], o["e"][q]):
        tr[(e, b)] = tr.get((e, b), 0.) + en
    m = (np.abs(x[:, 0]) == 130) & (o["pt"] > 10) & (np.abs(o["eta"]) > 1.6) & (
        np.abs(o["eta"]) < 2.9) & np.isin(np.abs(o["domPdg"]), CH) & (o["domKey"] >= 0)
    r = [(tr.get((e, b), 0.), en, t, dd / max(dt, 1e-9), s) for e, b, en, t, dd, dt, s in zip(ev[m],
                                                                                              o["domKey"][m], o["e"][m], o["domE"][m], o["domDep"][m], o["domTot"][m], o["domSignal"][m])]
    return r, f["pfObjectNtuplizer/Events"].num_entries


if __name__ == "__main__":
    with ProcessPoolExecutor(32) as ex:
        for d in sys.argv[2:]:
            ns = sorted(x.rsplit("/", 1)[1] for x in glob.glob(f"{d}/{L[0]}/*.root"))
            print(d.rsplit("/", 1)[1])
            for l in L:
                p = list(ex.map(read, [(d, l, n) for n in ns]))
                r = np.array([y for x in p for y in x[0]])
                n = sum(x[1] for x in p)
                w = r[:, 0] > 0
                big = r[:, 3] > .5
                print(f"  {l:5s} all {len(r) /
                                      n:.4f} signal {r[:, 4].astype(bool).sum() /
                                                     n:.4f} | with a charged candidate on the same particle {w.sum() /
                                                                                                             n:.4f} (neutral E / true E median {np.median(r[w, 1] /
                                                                                                                                                          r[w, 2]) if w.any() else 0:.2f}) | without {(~w).sum() /
                                                                                                                                                                                                      n:.4f}, of these with > 50% of its deposit {(~w & big).sum() /
                                                                                                                                                                                                                                                  n:.4f}, E / true E {np.median(r[~w, 1] /
                                                                                                                                                                                                                                                                                r[~w, 2]):.2f} | extra energy per event {r[w, 1].sum() /
                                                                                                                                                                                                                                                                                                                         n:.2f} GeV")

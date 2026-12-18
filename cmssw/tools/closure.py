"""Energy closure of the HGCAL cells and particles. usage: closure.py <file with the trees of TruthClosureProbe>
Calibration: for each cell type and layer, the median of rechit energy / simulated energy of the cells with one particle.
Expected energy of a cell: this factor times its simulated energy."""
import sys

import numpy as np
import uproot


def main():
    f = uproot.open(sys.argv[1])
    c = f["truthClosure/cells"].arrays(library="np")
    p = f["truthClosure/particles"].arrays(library="np")
    nEvents = len(np.unique(c["lumi"].astype(np.int64) * 10**9 + c["event"].astype(np.int64)))
    key = c["det"] * 1000 + c["type"] * 100 + c["layer"]
    known = c["simBoundary"] > 0
    single = known & (c["nBoundary"] == 1) & (c["recE"] > 0.1)
    expected = np.full(len(key), np.nan)
    for k in np.unique(key[single]):
        expected[key == k] = np.median(c["recE"][single & (key == k)] / c["simAll"][single & (key == k)])
    expected *= c["simAll"]
    total = c["recE"].sum()
    print(f"events {nEvents}, rechit energy per event {total / nEvents:.0f} GeV, cells per event {len(key) // nEvents}")
    print(f"energy in cells without a particle of the graph {c['recE'][c['simAll'] <= 0].sum() / total:.4f}, "
          f"without a particle at the calorimeter boundary {c['recE'][~known].sum() / total:.4f}")
    print(f"expected energy / rechit energy, all cells {np.nansum(expected) / total:.3f}")
    ratio = c["recE"] / np.where(expected > 0, expected, np.nan)
    for lo, hi in ((0, 0.5), (0.5, 0.8), (0.8, 1.25), (1.25, 2), (2, 5), (5, 20), (20, 1e9)):
        m = known & (ratio >= lo) & (ratio < hi)
        print(f"  rechit / expected {lo:g}-{hi:g}: cells {m.sum() / known.sum():.4f}, energy {c['recE'][m].sum() / total:.4f}")
    high = known & (ratio > 2)
    print(f"unexplained excess of the cells above 2 x expected, share of all energy {(c['recE'] - expected)[high].sum() / total:.4f}")
    for lo, hi in ((0.05, 0.5), (0.5, 2), (2, 10), (10, 1e9)):
        q = (c["recE"] >= lo) & (c["recE"] < hi)
        if q.any():
            e = c["recE"][q].sum()
            print(f"  cells of {lo:g}-{hi:g} GeV: per event {q.sum() / nEvents:.1f}, energy without a particle "
                  f"{c['recE'][q & ~known].sum() / e:.3f}, in cells above 2 x expected {c['recE'][q & high].sum() / e:.3f}")
    pdg, eta = np.abs(p["pdg"]), np.abs(p["eta"])
    for signal in (1, 0):
        for name, species in (("photon", pdg == 22), ("charged hadron", np.isin(pdg, (211, 321, 2212)))):
            for lo, hi in ((1, 3), (3, 10), (10, 1e9)):
                k = (p["signal"] == signal) & species & (p["e"] > lo) & (p["e"] < hi) & (eta > 1.6) & (eta < 2.9)
                if k.sum() > 10:
                    q = np.round(np.percentile(p["recE"][k] / p["e"][k], [16, 50, 84, 99]), 2)
                    print(f"{'signal' if signal else 'pile-up'} {name} E {lo:g}-{hi:g}: n {k.sum()}, reconstructed / true energy, 16/50/84/99% {q}")
    hot = (p["recE"] > 3 * p["e"]) & (p["recE"] > 10)
    print(f"particles above 10 GeV with > 3 x their energy: {hot.sum() / nEvents:.1f} per event, energy share {p['recE'][hot].sum() / p['recE'].sum():.4f}")


if __name__ == "__main__":
    main()

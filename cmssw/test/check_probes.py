"""Known-answer test of the probes. usage: check_probes.py probes.root   (output of runProbes_cfg.py on Z->ee events)
Each check states a property that a correct probe has. The script ends with exit code 1 if one check fails."""
import sys

import numpy as np
import uproot

f = uproot.open(sys.argv[1])
failed = []


def check(name, ok, value):
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {value}")
    if not ok:
        failed.append(name)


def tree(name):
    return f[name].arrays(library="np")


def key(t):
    return t["lumi"].astype(np.int64) * 2**40 + t["event"].astype(np.int64)


def electrons(pdg, energy, eta):
    return (np.abs(pdg) == 11) & (energy > 20) & (np.abs(eta) > 1.7) & (np.abs(eta) < 2.8)


# All trees: the same events.
hyps, stage, stageSim, objs = tree("hypDumper/hyps"), tree("stageProbe/ts"), tree("stageProbeSim/ts"), tree("stageProbe/objs")
cands, cells, groups = tree("energyProbe/cands"), tree("truthClosure/cells"), tree("calibProbe/groups")
gun, reco = tree("egProbe/gun"), tree("egProbe/obj")
pf = f["pfObjectNtuplizer/Events"].arrays(["lumi", "event", "chk_nPFTICLMismatch", "chk_nTracksterMismatch", "tp_energy", "tp_eta", "tp_pdgId", "tp_rawE", "pair_tp", "pair_fracLC"],
                                           library="np")
trees = {"pfObjectNtuplizer": pf, "egProbe": reco, "hypDumper": hyps, "stageProbe": stage, "energyProbe": cands, "truthClosure": cells, "calibProbe": groups}
check("every tree has the same events", all(set(key(t)) == set(key(pf)) for t in trees.values()), len(set(key(pf))))
check("pfObjectNtuplizer: one row per event", len(pf["event"]) == len(set(key(pf))), len(pf["event"]))

# TruthClosureProbe: the rechit energy of a cell agrees with its simulated energy times one factor per layer and cell type.
kind = cells["det"] * 1000 + cells["type"] * 100 + cells["layer"]
one = (cells["nBoundary"] == 1) & (cells["recE"] > 0.1) & (cells["simAll"] > 0)
factor = {q: np.median(cells["recE"][one & (kind == q)] / cells["simAll"][one & (kind == q)]) for q in np.unique(kind[one])}
expected = np.array([factor.get(q, np.nan) for q in kind]) * cells["simAll"]
has = expected > 0
near = np.abs(cells["recE"][has] / expected[has] - 1) < 0.25
check("truthClosure: cells within 25% of the calibrated simulated energy, share > 0.9", near.mean() > 0.9, round(float(near.mean()), 3))
lost = cells["recE"][cells["simBoundary"] <= 0].sum() / cells["recE"].sum()
check("truthClosure: energy without a particle at the calorimeter boundary, share < 0.06", lost < 0.06, round(float(lost), 4))
ratio = np.max(cells["simBoundary"] / np.maximum(cells["simAll"], 1e-12))
check("truthClosure: no simulated energy counts twice at the calorimeter boundary, boundary / all <= 1.001", ratio <= 1.001, round(float(ratio), 4))

# EGStudyTruthProbe: a prompt electron is one object with everything that it radiates, and the reco electron finds it.
e = electrons(gun["pdg"], gun["e"], gun["eta"])
share = gun["dep"][e] / gun["e"][e]
check("egProbe: prompt electrons, at least 5", e.sum() >= 5, int(e.sum()))
check("egProbe: deposit / energy of each prompt electron in 0.6-1.3, share > 0.9", np.mean((share > 0.6) & (share < 1.3)) > 0.9, f"{np.mean((share > 0.6) & (share < 1.3)):.2f}, median {np.median(share):.2f}")
for k, name in enumerate(("supercluster", "photon", "GsfElectron", "TICL candidate", "e/gamma trackster")):
    found = [np.any((key(reco) == ev) & (reco["domKey"] == obj) & (reco["kind"] == k) & (reco["domDep"] > 0.5 * reco["domTot"]))
             for ev, obj in zip(key(gun)[e], gun["key"][e])]
    check(f"egProbe: prompt electrons with > 50% of the deposit in one {name}, share > 0.8", np.mean(found) > 0.8, round(float(np.mean(found)), 2))
check("egProbe: no object holds more of a particle than its deposit", np.all(reco["domDep"] <= 1.02 * reco["domTot"] + 1e-3), int(np.sum(reco["domDep"] > 1.02 * reco["domTot"] + 1e-3)))

# StageTruthProbe: shares of the right objects.
for name, t in (("stageProbe", stage), ("stageProbeSim", stageSim)):
    q = t["truthDeposit"] > 0
    s = np.stack(t["frac"][q]).sum(axis=1)
    check(f"{name}: species fractions add up to 1", np.all(np.abs(s - 1) < 1e-3), f"max deviation {np.abs(s - 1).max():.1e}")
    check(f"{name}: completeness <= 1.02", t["completeness"].max() <= 1.02, round(float(t["completeness"].max()), 3))
big = (stage["truthDeposit"] > 0) & (stage["rawE"] > 5)
r = np.median(stage["truthDeposit"][big] / stage["rawE"][big])
check("stageProbe: truth deposit / raw energy above 5 GeV, median in 0.9-1.1", 0.9 < r < 1.1, round(float(r), 3))
q = (objs["stage"] == objs["stage"].max()) & (objs["signal"] == 1) & electrons(objs["pdg"], objs["objE"], objs["eta"])
found = np.sum((objs["bestCompl"][q] > 0.5) & (objs["bestPurity"][q] > 0.5)) / e.sum()
check("stageProbe: prompt electrons with > 50% of the deposit in one pure final trackster, share > 0.8", found > 0.8, round(float(found), 2))

# HypothesisTruthDumper: labels and features.
q = (hyps["type"] == 1) & (hyps["signal"] == 1) & (hyps["rawE"] > 10)
check("hypDumper: electron hypotheses on signal objects with the label 1, share > 0.7", q.any() and hyps["label"][q].mean() > 0.7, f"{hyps['label'][q].mean():.2f} of {q.sum()}")
check("hypDumper: completeness <= 1.02", hyps["completeness"].max() <= 1.02, round(float(hyps["completeness"].max()), 3))
for name in ("hypDumper/hyps", "hypDumper/neutrals"):
    x = np.stack(f[name]["x"].array(library="np"))
    check(f"{name}: finite features", np.isfinite(x).all(), x.shape)

# The copies with the simulated energy: the same rows as the originals, other truth shares.
for name in ("hypDumper/hyps", "energyProbe/cands"):
    n, m = f[name].num_entries, f[name.replace("/", "Sim/")].num_entries
    check(f"{name}: the copy with the simulated energy has the same rows", n == m > 0, (n, m))

# CandidateEnergyProbe: the truth energy of the footprint.
check("energyProbe: the main particle has no more energy than the footprint", np.all(cands["domFootE"] <= 1.001 * cands["footTruthE"] + 1e-3), int(np.sum(cands["domFootE"] > 1.001 * cands["footTruthE"] + 1e-3)))
q = (cands["nTk"] == 0) & (cands["candRawE"] > 5) & (cands["footTruthE"] > 0)
r = np.median(cands["footTruthE"][q] / cands["candRawE"][q])
check("energyProbe: truth energy / raw energy of neutral candidates above 5 GeV, median in 0.85-1.1", 0.85 < r < 1.1, round(float(r), 3))
q = (cands["nTk"] > 0) & (np.abs(cands["pdg"]) == 11) & (cands["candE"] > 20) & (np.abs(cands["tkTruthPdg"]) == 11) & (cands["tkTruthSignal"] == 1)
same = cands["domPdg"][q] == cands["tkTruthPdg"][q]
check("energyProbe: electron candidates with the same truth for track and footprint, share > 0.8", q.any() and same.mean() > 0.8, f"{same.mean():.2f} of {q.sum()}")

# TICLCalibrationProbe: the rows follow the tracks.
check("calibProbe: one track energy per track", all(len(a) == n for a, n in zip(groups["trkE"], groups["nTracks"])), len(groups["nTracks"]))
q = (groups["hadronic"] == 1) & (groups["nTracks"] == 1) & (groups["rawE"] > 10)
r = np.array([a[0] / b[0] for a, b, p in zip(groups["trkE"][q], groups["trkTrueE"][q], groups["trkPurity"][q]) if p[0] >= 0.9])
check("calibProbe: track energy within 10% of its true particle, share > 0.9", len(r) > 0 and np.mean(np.abs(r - 1) < 0.1) > 0.9, f"{np.mean(np.abs(r - 1) < 0.1):.2f} of {len(r)}")

matched = np.concatenate([e > 0 for e in groups["trkTrueE"]])
check("calibProbe: tracks with a truth particle, share > 0.9", matched.mean() > 0.9, round(float(matched.mean()), 3))
one = np.array([n == 1 and e[0] > 20 and p[0] >= 0.9 and abs(d[0]) == 211 for n, e, p, d in zip(groups["nTracks"], groups["trkTrueE"], groups["trkPurity"], groups["trkTruePdg"])])
r = np.median(groups["grpAllE"][one] / groups["grpTrueE"][one]) if one.any() else 0.0
check("calibProbe: energy of a charged pion above 20 GeV in all cells / its true energy, median in 0.5-1.1", 0.5 < r < 1.1, f"{r:.3f} of {one.sum()}")
r = np.median(groups["grpInE"][one] / np.maximum(groups["grpAllE"][one], 1e-6)) if one.any() else 0.0
check("calibProbe: share of this energy in the trackster of the track, median in 0.3-1", 0.3 < r <= 1.001, f"{r:.3f} of {one.sum()}")
q = groups["rawE"] > 10
r = np.median(groups["tsTruthEReco"][q] / groups["rawE"][q])
check("calibProbe: energy of the cells with simulated energy / raw energy of the trackster, median in 0.9-1.02", 0.9 < r < 1.02, round(float(r), 3))

# PFObjectNtuplizer: each signal electron has its energy and is found, and the particle-flow candidates agree with the TICL candidates.
raw, best = [], []
for energy, eta, pdg, rawE, pair, frac in zip(*(pf[n] for n in ("tp_energy", "tp_eta", "tp_pdgId", "tp_rawE", "pair_tp", "pair_fracLC"))):
    for j in np.flatnonzero(electrons(pdg, energy, eta)):
        raw.append(rawE[j] / energy[j])
        best.append(max(frac[pair == j], default=0.0))
raw, best = np.array(raw), np.array(best)
check("pfObjectNtuplizer: raw energy / energy of the signal electrons in 0.6-1.3, share > 0.9", len(raw) > 0 and np.mean((raw > 0.6) & (raw < 1.3)) > 0.9, f"{np.mean((raw > 0.6) & (raw < 1.3)):.2f} of {len(raw)}")
check("pfObjectNtuplizer: signal electrons with > 50% of the energy in one candidate, share > 0.8, and no share above 1.02",
      np.mean(best > 0.5) > 0.8 and best.max() <= 1.02, f"{np.mean(best > 0.5):.2f}, max {best.max():.2f}")
for n in ("chk_nPFTICLMismatch", "chk_nTracksterMismatch"):
    check(f"pfObjectNtuplizer: {n} is 0", (pf[n] == 0).all(), int(pf[n].sum()))
sys.exit(1 if failed else 0)

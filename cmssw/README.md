# CMSSW study code of the dumps and probes

These are study packages, not for integration in CMSSW. Copy a package into `<area>/src` and run `scram b` (on one
socket).

| package | plugin | gives | used by |
|---|---|---|---|
| `CornettoStudy/Probe` | `StageTruthProbe` | truth of every trackster per stage: species fractions, purity, completeness | `showerShapePID` (probe chains) |
| `CornettoStudy/Probe` | `HypothesisTruthDumper` | hypotheses of the interpretation with their features and truth | `interpretation` (hypothesis and species rows) |
| `CornettoStudy/Probe` | `CandidateEnergyProbe` | energy inputs and truth of each TICL candidate | `interpretation` (share rows) |
| `CornettoStudy/Probe` | `TICLCalibrationProbe` | charged hadrons that share a trackster | `chargedEnergy` |
| `EGStudy/Probe` | `EGStudyTruthProbe` | truth of superclusters, photons, GsfElectrons and candidates | `egammaSuperClusters/score_type` |
| `MLPFPlots/Ntuplizer` | `PFObjectNtuplizer` | truth particles per level with the best candidate by shared layer-cluster energy, jets, MET | efficiency, jet and MET studies |
| `HGCalStudy/TruthClosure` | `TruthClosureProbe` | reconstructed and simulated energy of every cell and of every particle | check of the truth itself |
| `SC3Study/Dump` | `EGammaSCFeatureDumper` | supercluster regression rows | `egammaSuperClusters/regression` |

All packages except `SC3Study/Dump` are built and tested in `CMSSW_20_1_0_pre6` with the branch `ticlv6-modifier` of
felicepantaleo/cmssw (commit 09fcca46e2f) and patch 0002. `SC3Study/Dump` is the version of `CMSSW_20_1_0_pre4`; it is not
tested in pre6. The models of the top README were trained with the versions of these probes in commit 5a993df of this
repository.

The probes read the MC-truth graph (`truthLogicalGraphProducer`, `truthLogicalGraphHitIndexProducer`) and the truth
targets and associators of the truth validation. So the DIGI file must hold the truth graph.

## Build and test

```bash
# In a CMSSW_20_1_0_pre6 area with ticlv6-modifier and all packages that depend on its changes.
cd $CMSSW_BASE/src
git apply <ticl-ml>/cmssw/patches/0002-hypothesis-dump-pre6.patch
cp -r <ticl-ml>/cmssw/{CornettoStudy,EGStudy,MLPFPlots,HGCalStudy} .
cp <ticl-ml>/cmssw/patches/neutralShare_ones_study.onnx RecoTICL/Interpretation/data/neutralEnergy/
scram b -j 16

# RECO configuration, then every probe on Z->ee events at PU200, then the known answers.
cmsDriver.py step3 -s RAW2DIGI,RECO -n -1 --conditions auto:phase2_realistic_T35 --geometry ExtendedRun4D127 \
  --era Phase2C26I13M9 --procModifiers ticl_v6 --nThreads 8 --nStreams 4 --datatier RECO --eventcontent RECO \
  --filein file:digi.root --fileout file:reco.root --no_exec --python_filename reco_v6.py \
  --customise MLPFPlots/Ntuplizer/customiseNtuple.customiseNtuple
cmsRun -n 16 <ticl-ml>/cmssw/test/runProbes_cfg.py reco_v6.py digi.root 24
python3 <ticl-ml>/cmssw/test/check_probes.py probes.root
```

`check_probes.py` must end with exit code 0. Run it after each change of a probe, of the truth packages or of the
release, before a production. It needs events with prompt electrons in HGCAL. A new probe gets at least one check with a
known physics answer. A check that holds by construction (shares that add up to 1) does not find a wrong truth.

## tools (Python 3.12 or later, for example the one of CMSSW)

- `dump_block.py`: `add_dumps(process)` adds the training dumps to a RECO process. `trkVar` of the calibration rows uses
  `hadronicTrackMomentumErrorScale` of the chain. The truth particle of a track is defined in `TrackTruth.h`. Do not mix
  these rows with rows of an earlier version in one training.
- `closure.py <file>`: closure of the cells and particles from `TruthClosureProbe`.
- `eg_ab.py`, `eg_candtype.py`, `eg_double.py`: electrons and photons, candidate types and double counting, for several
  settings on the same events. Layout of the input: `<task dir>/<setting>/<file>.root`, the same file names for each
  setting.

## Energy of the truth shares (`CellScale.h`)

The simulated energy of a hit is the energy in the sensor. Its ratio to the shower energy changes with the layer and the
sensor type: 15.7 between the largest and the smallest factor, measured on 24 Z->ee PU200 events. So a sum of simulated
energies over layers is not an energy.

With the parameter `recHits`, the probes `StageTruthProbe`, `HypothesisTruthDumper` and `CandidateEnergyProbe` scale the
simulated energy of each cell to its rechit energy. With an empty `recHits` they use the simulated energy, as in the
dumps of the models in the top README. `TICLCalibrationProbe` always needs `recHits`. On the same events, the label "EM fraction >= 0.5" of the final tracksters changes
for 3% (raw energy 2-5 GeV), 5% (5-20 GeV) and 11% (above 20 GeV) of them. Do not mix rows of the two definitions in one
training.

`PFObjectNtuplizer` and `TICLCalibrationProbe` divide the rechit energy of a cell by the simulated energy of all particles
of the graph. The other probes divide it by the simulated energy of the particles at the calorimeter boundary. The two differ in the cells with
hits of particles that are not below a boundary particle.

## Known mistakes

Each line cost a wrong result or a lost day.

Truth:
- Match with the truth graph only, never with dR.
- State the level and the working point of each truth number.
- A prompt electron that radiates before HGCAL deposits nothing itself: its descendants do. The probe of commit 5a993df
  gave such electrons a deposit of zero. A prompt electron or photon is now one truth object with all its descendants.
- Do not compare a sum of simulated energies with a reconstructed energy, or between layers (see `CellScale.h`).
- A reconstructed energy far above the energy of the particle is not always a defect of the probe. About 15 particles
  per PU200 event have more than 3 times their energy (above 10 GeV). In most of them one cell holds most of the energy.
  Check the cells with `TruthClosureProbe` first.
- "Not from a prompt particle" is not "fake". At PU200 most such candidates above 10 GeV are hadrons of the pile-up.
  Split them by type and by main truth particle (`eg_candtype.py`) before you call them fakes.

Dumps:
- `StageTruthProbe`: `dump_block.py` gives the same mask for every stage, because the masks of the recovery stage exist
  only as SoA. So the columns `mask` (tree `lcs`) and `afterFilter` (tree `objreg`) have no meaning in these dumps. The
  other columns do not use the masks.
- `HypothesisTruthDumper` and `StageTruthProbe`: the truth objects of the signal are the legs of the final state. For
  pile-up, each particle at the calorimeter boundary is its own object. So a pile-up photon that converts in the tracker
  is two electrons, and its photon hypothesis without tracks has the label 0. A pile-up pi0 is two photons.
- `appendSubgraphHits` gives a cell once for each descendant with a hit in it. Use `truth::SubgraphHitView` when you count
  cells or look for the leading cell. Sums do not change.
- Two candidate collections can point to different trackster collections. Match them by the trackster index only when both
  have the same `candidateTracksters.assignment`.
- `HypothesisTruthDumper`: the features are the values before `boundHypothesisFeatures`. Apply the same bounds in the
  training.
- `dumpHypotheses` is a new parameter. In a configuration that was pickled before the patch, set it as
  `cms.bool(True)`, not as `True`.
- The share dump needs the model `neutralShare_ones_study.onnx` in the candidate producer. Without it the rows hold the
  energy after the current share model.
- Use lumi and event together as the key. The event number alone repeats in merged files. Keep 64-bit integers: a sum of
  a signed and an unsigned 64-bit array in numpy is a float.

Production:
- Jobs on different grid nodes do not give the same output from the same input. Run the reference and all variants in one
  job on one DIGI file.
- Python 3.14 starts the workers of `ProcessPoolExecutor` with a new interpreter. A script needs
  `if __name__ == "__main__":`.
- An area tarball for grid jobs has no `BuildFile.xml`. Probes that use ONNX Runtime or DQM headers do not compile
  against it. Build in a full area.
- A new plugin that cmsRun does not find: run `edmPluginRefresh` on the library.
- Declare optional products with `consumes` and an empty tag check. `mayConsume` does not compile for these probes in
  pre6.

## patches

- `0001-study-only-hypothesis-dump.patch`: the parameter `dumpHypotheses` of `TICLInterpretationProducer`. With
  `dumpHypotheses = True` the producer puts flat products of the hypotheses: model features, weights and acceptance,
  the claimed layer clusters and the photon-winner flag of each neutral. `HypothesisTruthDumper` reads them. It is
  on top of the RecoTICL code of `ticlv6-modifier` (see the top README).
- `0002-hypothesis-dump-pre6.patch`: the same change for `ticlv6-modifier` 09fcca46e2f.
- `neutralShare_ones_study.onnx`: a share model with output 1. The share dumps use it, so the candidates keep the full
  trackster energy. Install it as `RecoTICL/Interpretation/data/neutralEnergy/neutralShare_ones_study.onnx`.

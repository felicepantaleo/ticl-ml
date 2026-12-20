"""Adds the training dumps to a full RECO process: truth of every trackster per stage, hypotheses, share and calibration rows, and the tracksters (EDM)."""
import FWCore.ParameterSet.Config as cms


REC_HITS = ("HGCalRecHit:HGCEERecHits", "HGCalRecHit:HGCHEFRecHits", "HGCalRecHit:HGCHEBRecHits")


def add_dumps(process, calibrated=True, simCopy=False):
    """The ntuplizers go on their own path; the candidates keep the interpretation tracksters and the full energy.
    calibrated: the truth shares use the rechit energy of each cell, else the simulated energy (CellScale.h).
    simCopy: a second copy of three dumpers (hypDumperSim, stageProbeSim, energyProbeSim) uses the simulated energy."""
    recHits = cms.VInputTag(*(REC_HITS if calibrated else ()))
    interp, graph, index = "ticlTracksterInterpretations", cms.InputTag("truthLogicalGraphProducer"), cms.InputTag("truthLogicalGraphHitIndexProducer")
    lcs, tracks = cms.InputTag("hgcalMergeLayerClusters"), cms.InputTag("generalTracks")
    trackTruth = cms.InputTag("allTrackToTruthBranchAssociators", "generalTracksRecoToTruthFixed")
    legs = cms.InputTag("truthBranchTargets", "truthToRecoTargetsReconstructableFinalState")
    process.ticlTracksterInterpretations.dumpHypotheses = cms.bool(True)
    process.hypDumper = cms.EDAnalyzer("HypothesisTruthDumper", hypothesisModule=cms.string(interp), layerClusters=lcs, tracks=tracks,
                                       trackRecoToTruth=trackTruth, graph=graph, hitIndex=index, legs=legs, maxSharedFraction=cms.double(0.2), recHits=recHits)
    process.stageProbe = cms.EDAnalyzer(
        "StageTruthProbe", layerClusters=lcs,
        # One mask for all stages: the columns mask (lcs) and afterFilter (objreg) have no meaning here. The training reads ts.
        masks=cms.VInputTag(*["hgcalMergeLayerClusters:InitialLayerClustersMask"] * 5),
        tracksters=cms.VInputTag("ticlTrackstersCLUEstering", "ticlTrackstersRecovery", "ticlTracksterLinks",
                                 "ticlTracksterLinksSuperclusteringDNN", interp),
        candidates=cms.InputTag("ticlCandidate"), graph=graph, hitIndex=index, legs=legs, trackRecoToTruth=trackTruth,
        lcAllAbove=cms.double(1.0), lcPrescale=cms.uint32(20), minObjDeposit=cms.double(1.0 if calibrated else 0.01), recHits=recHits)
    process.ticlCandidate.neutralShareModel = "RecoTICL/Interpretation/data/neutralEnergy/neutralShare_ones_study.onnx"
    process.ticlCandidate.neutralMinEnergy = 0.
    process.ticlCandidate.candidateTracksters.assignment = "none"
    if hasattr(process, "ticlCandidateAllShare"):  # egProbe matches it to ticlCandidate by the trackster index
        process.ticlCandidateAllShare.candidateTracksters.assignment = "none"
    process.truthBranchTargetsNoFloor = process.truthBranchTargets.clone()
    process.truthBranchTargetsNoFloor.branchSelector.ptMin = 0.0
    process.truthBranchTracksterAssociatorsNoFloor = process.truthBranchTracksterAssociators.clone(
        recoCollections=[interp], targetsSrc=("truthBranchTargetsNoFloor", "selectedRoots"),
        assignableTargetsSrc=("truthBranchTargetsNoFloor", "assignableRoots"))
    process.energyProbe = cms.EDAnalyzer(
        "CandidateEnergyProbe", candidates=cms.InputTag("ticlCandidate"), tracks=tracks, trackMode=cms.InputTag(interp, "trackMode"),
        trackRecoToTruth=trackTruth, graph=graph, hitIndex=index,
        tracksterRecoToTruth=cms.InputTag("truthBranchTracksterAssociatorsNoFloor", interp + "RecoToTruthAdaptiveNominal"),
        layerClusters=lcs, tracksters=cms.InputTag(interp), minAbsEta=cms.double(1.5), maxAbsEta=cms.double(3.0), recHits=recHits)
    process.calibProbe = cms.EDAnalyzer(
        "TICLCalibrationProbe", tracksters=cms.InputTag(interp), trackToTrackster=cms.InputTag(interp, "trackToTrackster"),
        trackMode=cms.InputTag(interp, "trackMode"), tracks=tracks, trackRecoToTruth=trackTruth, graph=graph, hitIndex=index,
        tracksterRecoToTruth=process.energyProbe.tracksterRecoToTruth, layerClusters=lcs, recHits=cms.VInputTag(*REC_HITS),
        trackMomentumErrorScale=cms.double(process.ticlCandidate.hadronicTrackMomentumErrorScale.value()))
    process.dumpTask = cms.Task(process.truthBranchTargets, process.allTrackToTruthBranchAssociators, process.truthBranchTargetsNoFloor,
                                process.truthBranchTracksterAssociatorsNoFloor)
    process.dumpPath = cms.EndPath(process.hypDumper + process.stageProbe + process.energyProbe + process.calibProbe, process.dumpTask)
    if simCopy:
        process.hypDumperSim = process.hypDumper.clone(recHits=cms.VInputTag())
        process.stageProbeSim = process.stageProbe.clone(recHits=cms.VInputTag(), minObjDeposit=cms.double(0.01))
        process.energyProbeSim = process.energyProbe.clone(recHits=cms.VInputTag())
        process.dumpPath += process.hypDumperSim + process.stageProbeSim + process.energyProbeSim
    process.pidOut = cms.OutputModule("PoolOutputModule", fileName=cms.untracked.string("tracksters.root"), outputCommands=cms.untracked.vstring(
        "drop *", "keep ticlTracksters_ticlTrackstersCLUEstering__*", f"keep ticlTracksters_{interp}__*"))
    process.pidOutPath = cms.EndPath(process.pidOut)
    process.schedule.extend([process.dumpPath, process.pidOutPath])

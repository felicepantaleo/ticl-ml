import os

import FWCore.ParameterSet.Config as cms


def customiseNtuple(process):
    """Run the RECO modules that the ntuple needs, write the ntuple, and write no EDM output."""
    from MLPFPlots.Ntuplizer.pfObjectNtuplizer_cfi import pfObjectNtuplizer

    process.pfObjectNtuplizer = pfObjectNtuplizer.clone(codeId = os.environ.get("CODE_ID", ""))
    # The pattern recognition, its recovery step and the linking of each version.
    fromSoA = process.ticlTracksterLinks.type_() == "TracksterLinksFromSoAProducer"
    process.pfObjectNtuplizer.tracksters = ["ticlTrackstersCLUEstering" if fromSoA else "ticlTrackstersCLUE3DHigh",
                                            "ticlTrackstersRecovery", "ticlTracksterLinks"]
    # Only the truth-graph maps that the ntuple reads: level members, tracks and TICL candidates.
    process.load("SimGeneral.TruthGraphAssociatorProducers.truthGraphAssociators_cff")
    process.ntupleTruthTask = cms.Task(process.truthBranchTargets, process.allTrackToTruthBranchAssociators,
                                       process.truthBranchCandidateAssociators)
    process.ntuplePath = cms.EndPath(process.pfObjectNtuplizer, process.ntupleTruthTask)
    for path in list(process.schedule):
        if path.label().endswith("output_step"):
            process.schedule.remove(path)
    process.schedule.append(process.ntuplePath)
    process.TFileService = cms.Service("TFileService", fileName = cms.string("ntuple.root"))
    process.options.accelerators = cms.untracked.vstring("cpu")
    process.options.numberOfThreads = 8
    process.options.numberOfStreams = 4
    process.MessageLogger.cerr.FwkReport.reportEvery = 10
    return process

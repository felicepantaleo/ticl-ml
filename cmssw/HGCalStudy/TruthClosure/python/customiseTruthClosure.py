"""Study customise, not for integration: adds TruthClosureProbe on its own path to a RECO process that reads a DIGI file with the truth graph."""
import FWCore.ParameterSet.Config as cms


def customise(process):
    from HGCalStudy.TruthClosure.truthClosureProbe_cfi import truthClosureProbe
    process.truthClosure = truthClosureProbe.clone()
    process.truthClosurePath = cms.EndPath(process.truthClosure)
    process.schedule.append(process.truthClosurePath)
    return process

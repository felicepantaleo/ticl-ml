"""Runs every probe on one RECO process. usage: cmsRun runProbes_cfg.py <RECO cfg.py or pickled process> <DIGI file> <events>
The process is a RECO job with ticl_v6. The DIGI file holds the truth graph."""
import os
import pickle
import sys

import FWCore.ParameterSet.Config as cms

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from dump_block import add_dumps

cfg, digi, events = sys.argv[-3:]
if cfg.endswith(".py"):
    with open(cfg) as f:
        scope = {}
        exec(compile(f.read(), cfg, "exec"), scope)
        process = scope["process"]
else:
    with open(cfg, "rb") as f:
        process = pickle.load(f)
if not hasattr(process, "pfObjectNtuplizer"):
    from MLPFPlots.Ntuplizer.customiseNtuple import customiseNtuple
    customiseNtuple(process)
if not hasattr(process, "egProbe"):
    from EGStudy.Probe.customiseEGProbe import customise as addEGProbe
    if not hasattr(process, "truthBranchValidationPath"):
        process.truthBranchValidationPath = cms.EndPath()
        process.schedule.append(process.truthBranchValidationPath)
    addEGProbe(process)
# Two copies of the stage probe on the same events: truth shares with the calibrated and with the simulated energy.
add_dumps(process)
process.stageProbeSim = process.stageProbe.clone(recHits=cms.VInputTag(), minObjDeposit=0.01)
process.dumpPath += process.stageProbeSim
from HGCalStudy.TruthClosure.customiseTruthClosure import customise as addClosure
addClosure(process)
process.TFileService = cms.Service("TFileService", fileName=cms.string("probes.root"))
process.source.fileNames = cms.untracked.vstring(digi if ":" in digi else "file:" + digi)
process.maxEvents.input = int(events)

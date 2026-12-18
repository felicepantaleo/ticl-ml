// Study probe, not for integration. Tests if the energy of the HGCAL rechits agrees with the simulated energy of the
// particles of the truth graph.
//   cells      one row per rechit: rechit energy, simulated energy of all particles of the graph and of the particles
//              at the calorimeter boundary, number of boundary particles.
//   particles  one row per boundary particle with HGCAL hits: momentum, simulated energy, and its share of the rechit
//              energy when each cell is divided by the simulated energies; energy, detector and layer of its leading cell.
#include <cmath>
#include <span>
#include <unordered_map>
#include <vector>

#include "CommonTools/UtilAlgos/interface/TFileService.h"
#include "DataFormats/ForwardDetId/interface/HGCScintillatorDetId.h"
#include "DataFormats/ForwardDetId/interface/HGCSiliconDetId.h"
#include "DataFormats/HGCRecHit/interface/HGCRecHitCollections.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/Framework/interface/one/EDAnalyzer.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/ServiceRegistry/interface/Service.h"
#include "PhysicsTools/TruthInfo/interface/SubgraphHitView.h"
#include "SimDataFormats/TruthInfo/interface/Graph.h"
#include "SimDataFormats/TruthInfo/interface/LogicalGraphHitIndex.h"
#include "TTree.h"

class TruthClosureProbe : public edm::one::EDAnalyzer<edm::one::SharedResources> {
public:
  explicit TruthClosureProbe(const edm::ParameterSet &cfg)
      : graphToken_(consumes(cfg.getParameter<edm::InputTag>("graph"))),
        hitIndexToken_(consumes(cfg.getParameter<edm::InputTag>("hitIndex"))),
        minCellEnergy_(cfg.getParameter<double>("minCellEnergy")) {
    usesResource(TFileService::kSharedResource);
    for (auto const &tag : cfg.getParameter<std::vector<edm::InputTag>>("recHits"))
      recHitTokens_.push_back(consumes<HGCRecHitCollection>(tag));
    edm::Service<TFileService> fs;
    cells_ = fs->make<TTree>("cells", "HGCAL rechits");
    cells_->Branch("event", &event_);
    cells_->Branch("lumi", &lumi_);
    cells_->Branch("det", &det_);
    cells_->Branch("layer", &layer_);
    cells_->Branch("type", &type_);
    cells_->Branch("recE", &recE_);
    cells_->Branch("time", &time_);
    cells_->Branch("simAll", &simAll_);
    cells_->Branch("simBoundary", &simBoundary_);
    cells_->Branch("nBoundary", &nBoundary_);
    particles_ = fs->make<TTree>("particles", "particles at the calorimeter boundary");
    particles_->Branch("event", &event_);
    particles_->Branch("lumi", &lumi_);
    particles_->Branch("pdg", &pdg_);
    particles_->Branch("signal", &signal_);
    particles_->Branch("e", &e_);
    particles_->Branch("pt", &pt_);
    particles_->Branch("eta", &eta_);
    particles_->Branch("simE", &simE_);
    particles_->Branch("recE", &recE_);
    particles_->Branch("nCells", &nCells_);
    particles_->Branch("leadE", &leadE_);
    particles_->Branch("leadDet", &leadDet_);
    particles_->Branch("leadLayer", &leadLayer_);
  }

  static void fillDescriptions(edm::ConfigurationDescriptions &descriptions) {
    edm::ParameterSetDescription desc;
    desc.add<edm::InputTag>("graph", edm::InputTag("truthLogicalGraphProducer"));
    desc.add<edm::InputTag>("hitIndex", edm::InputTag("truthLogicalGraphHitIndexProducer"));
    desc.add<std::vector<edm::InputTag>>("recHits",
                                         {edm::InputTag("HGCalRecHit", "HGCEERecHits"),
                                          edm::InputTag("HGCalRecHit", "HGCHEFRecHits"),
                                          edm::InputTag("HGCalRecHit", "HGCHEBRecHits")});
    desc.add<double>("minCellEnergy", 0.05);
    descriptions.addWithDefaultLabel(desc);
  }

  void analyze(const edm::Event &event, const edm::EventSetup &) override {
    struct Cell {
      float rec = 0.f, time = 0.f;
      double all = 0., boundary = 0.;
      int n = 0;
    };
    auto const &graph = event.get(graphToken_);
    auto const &index = event.get(hitIndexToken_);
    event_ = event.id().event();
    lumi_ = event.id().luminosityBlock();
    std::unordered_map<uint32_t, Cell> cells;
    for (auto const &token : recHitTokens_)
      for (auto const &hit : event.get(token)) {
        auto &cell = cells[hit.id().rawId()];
        cell.rec = hit.energy();
        cell.time = hit.time();
      }
    const unsigned int nParticles = graph.particles().size();
    using Hit = truth::LogicalGraphHitIndex::Hit;
    // One hit per cell and particle: the hits of the descendants in one cell are added.
    truth::SubgraphHitView view(index);
    std::vector<std::span<const Hit>> hitsOf(nParticles);
    for (unsigned int p = 0; p < nParticles; ++p) {
      for (auto const &hit : index.directHits(truth::HitChannel::Calo, p))
        if (auto it = cells.find(hit.detId); it != cells.end())
          it->second.all += hit.energy;
      if (!graph.particles()[p].isAtLevel(truth::LevelFlag::CaloBoundary))
        continue;
      hitsOf[p] = view.subgraphHits(truth::HitChannel::Calo, p);
      for (auto const &hit : hitsOf[p])
        if (auto it = cells.find(hit.detId); it != cells.end()) {
          it->second.boundary += hit.energy;
          ++it->second.n;
        }
    }
    for (auto const &[id, cell] : cells) {
      if (cell.rec < minCellEnergy_)
        continue;
      const DetId detId(id);
      det_ = detId.det();
      if (det_ == DetId::HGCalHSc) {
        const HGCScintillatorDetId tile(detId);
        layer_ = tile.layer();
        type_ = 3 + tile.type();
      } else {
        const HGCSiliconDetId silicon(detId);
        layer_ = silicon.layer();
        type_ = silicon.type();
      }
      recE_ = cell.rec;
      time_ = cell.time;
      simAll_ = cell.all;
      simBoundary_ = cell.boundary;
      nBoundary_ = cell.n;
      cells_->Fill();
    }
    for (unsigned int p = 0; p < nParticles; ++p) {
      double sim = 0., rec = 0.;
      nCells_ = 0;
      leadE_ = 0.f;
      uint32_t lead = 0;
      for (auto const &hit : hitsOf[p])
        if (auto it = cells.find(hit.detId); it != cells.end() && it->second.boundary > 0.) {
          sim += hit.energy;
          const float part = it->second.rec * hit.energy / it->second.boundary;
          rec += part;
          if (part > leadE_) {
            leadE_ = part;
            lead = hit.detId;
          }
          ++nCells_;
        }
      if (nCells_ == 0)
        continue;
      const DetId leadId(lead);
      leadDet_ = leadId.det();
      leadLayer_ = leadDet_ == DetId::HGCalHSc ? HGCScintillatorDetId(leadId).layer() : HGCSiliconDetId(leadId).layer();
      auto const &data = graph.particles()[p];
      pdg_ = data.pdgId;
      signal_ = data.isSignal();
      e_ = data.momentum.energy();
      pt_ = data.momentum.pt();
      eta_ = pt_ > 0.f ? data.momentum.eta() : 0.f;
      simE_ = sim;
      recE_ = rec;
      particles_->Fill();
    }
  }

private:
  const edm::EDGetTokenT<truth::Graph> graphToken_;
  const edm::EDGetTokenT<truth::LogicalGraphHitIndex> hitIndexToken_;
  std::vector<edm::EDGetTokenT<HGCRecHitCollection>> recHitTokens_;
  const double minCellEnergy_;
  TTree *cells_, *particles_;
  unsigned long long event_;
  unsigned int lumi_;
  int det_, layer_, type_, nBoundary_, pdg_, signal_, nCells_, leadDet_, leadLayer_;
  float recE_, time_, simAll_, simBoundary_, e_, pt_, eta_, simE_, leadE_;
};

DEFINE_FWK_MODULE(TruthClosureProbe);

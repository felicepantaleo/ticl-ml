// Study code, not for integration. Flat ntuple with one row per event: the stable generator particles, the
// particle-flow candidates with their PUPPI weights, the AK4 PUPPI and generator jets, and the missing pT.
//
// The match of reconstruction and truth uses the truth graph only:
//   tp_*    signal particles of two levels of the graph, with their raw energy in HGCAL: the rechit energies times the
//           simulated fraction of the particle in each cell;
//   lt_*    layer cluster to truth map, one entry per (layer cluster, particle): the raw energy of the particle in the
//           cells of the layer cluster;
//   pair_*  one entry per (particle, TICL candidate) that share energy. fracLC: the raw energy of the particle in the
//           layer clusters of the candidate over its raw energy in all layer clusters. fracHit: the fraction of the
//           candidate associator, whose denominator is the raw energy of the particle in all HGCAL rechits;
//   tc_*    TICL candidates with the particle of their calorimeter part and the particle of their track;
//   jg_*    one entry per (jet, generator jet) with a common particle: the pT of the jet constituents whose stable
//           generator particle is a constituent of the generator jet.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "CommonTools/UtilAlgos/interface/TFileService.h"
#include "DataFormats/CaloRecHit/interface/CaloCluster.h"
#include "DataFormats/Common/interface/ValueMap.h"
#include "DataFormats/DetId/interface/DetId.h"
#include "DataFormats/HGCRecHit/interface/HGCRecHitCollections.h"
#include "DataFormats/HGCalReco/interface/TICLCandidate.h"
#include "DataFormats/HGCalReco/interface/Trackster.h"
#include "DataFormats/HepMCCandidate/interface/GenParticle.h"
#include "DataFormats/JetReco/interface/GenJet.h"
#include "DataFormats/JetReco/interface/PFJet.h"
#include "DataFormats/METReco/interface/GenMET.h"
#include "DataFormats/METReco/interface/GenMETCollection.h"
#include "DataFormats/METReco/interface/PFMET.h"
#include "DataFormats/METReco/interface/PFMETCollection.h"
#include "DataFormats/Math/interface/Point3D.h"
#include "DataFormats/ParticleFlowCandidate/interface/PFCandidate.h"
#include "DataFormats/TrackReco/interface/Track.h"
#include "DataFormats/VertexReco/interface/Vertex.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/Framework/interface/one/EDAnalyzer.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/ServiceRegistry/interface/Service.h"
#include "FWCore/Utilities/interface/Exception.h"
#include "PhysicsTools/TruthInfo/interface/SubgraphHitView.h"
#include "SimDataFormats/Associations/interface/TICLAssociationMap.h"
#include "SimDataFormats/PileupSummaryInfo/interface/PileupSummaryInfo.h"
#include "SimDataFormats/TruthInfo/interface/Graph.h"
#include "SimDataFormats/TruthInfo/interface/LogicalGraphHitIndex.h"
#include "SimDataFormats/TruthInfo/interface/Particle.h"
#include "SimDataFormats/TruthInfo/interface/TruthGraph.h"
#include "Validation/TruthInfo/interface/CandidateTruthMatching.h"
#include "Validation/TruthInfo/interface/TruthBranchHistoProducerAlgo.h"

#include "TNamed.h"
#include "TTree.h"

namespace {
  // Kinematics of a collection, one entry per object.
  struct Kinematics {
    std::vector<float> pt, eta, phi, energy;

    void book(TTree& tree, std::string const& prefix) {
      tree.Branch((prefix + "_pt").c_str(), &pt);
      tree.Branch((prefix + "_eta").c_str(), &eta);
      tree.Branch((prefix + "_phi").c_str(), &phi);
      tree.Branch((prefix + "_energy").c_str(), &energy);
    }
    void clear() {
      for (auto* v : {&pt, &eta, &phi, &energy})
        v->clear();
    }
    template <typename T>
    void add(T const& object) {
      pt.push_back(object.pt());
      eta.push_back(object.eta());
      phi.push_back(object.phi());
      energy.push_back(object.energy());
    }
  };

  bool isNeutrino(int pdgId) {
    const int a = std::abs(pdgId);
    return a == 12 || a == 14 || a == 16;
  }

  using MapType = ticl::TICLAssociationMap<ticl::mapWithSharedEnergyAndScore>;
  using truth::candidate::LevelProjection;
  constexpr uint32_t kNone = truth::candidate::kNoParticle;
  constexpr std::size_t kNLevels = 2;
  constexpr std::array<const char*, kNLevels> kLevels{"StableDecayProducts", "CaloBoundary"};
  constexpr std::size_t kNWorkingPoints = 3;
  constexpr std::array<const char*, kNWorkingPoints> kWorkingPoints{"Fixed", "AdaptiveTight", "AdaptiveNominal"};

  bool isHGCal(uint32_t rawId) {
    const auto det = DetId(rawId).det();
    return det == DetId::HGCalEE || det == DetId::HGCalHSi || det == DetId::HGCalHSc;
  }

  // Named columns of one table. Every row fills every column.
  class Table {
  public:
    void book(TTree& tree, std::string const& prefix, std::vector<std::string> const& names) {
      columns_.resize(names.size());
      for (std::size_t i = 0; i < names.size(); ++i)
        tree.Branch((prefix + "_" + names[i]).c_str(), &columns_[i]);
    }
    void clear() {
      for (auto& c : columns_)
        c.clear();
    }
    void add(std::vector<float> const& row) {
      if (row.size() != columns_.size())
        throw cms::Exception("LogicError") << "a table row has " << row.size() << " values, not " << columns_.size();
      for (std::size_t i = 0; i < row.size(); ++i)
        columns_[i].push_back(row[i]);
    }

  private:
    std::vector<std::vector<float>> columns_;
  };
}  // namespace

class PFObjectNtuplizer : public edm::one::EDAnalyzer<edm::one::SharedResources> {
public:
  explicit PFObjectNtuplizer(edm::ParameterSet const&);
  static void fillDescriptions(edm::ConfigurationDescriptions&);

private:
  void analyze(edm::Event const&, edm::EventSetup const&) override;
  void fillTruth(edm::Event const&, std::vector<int> const& storedGenJet);

  const edm::EDGetTokenT<reco::GenParticleCollection> genParticleToken_;
  const edm::EDGetTokenT<math::XYZPointF> genVertexToken_;
  const edm::EDGetTokenT<reco::GenJetCollection> genJetToken_;
  const edm::EDGetTokenT<reco::GenMETCollection> genMetToken_;
  const edm::EDGetTokenT<std::vector<PileupSummaryInfo>> pileupToken_;
  const edm::EDGetTokenT<reco::PFCandidateCollection> candidateToken_;
  const edm::EDGetTokenT<edm::ValueMap<float>> puppiToken_;
  const edm::EDGetTokenT<reco::PFJetCollection> jetToken_;
  const edm::EDGetTokenT<reco::PFMETCollection> puppiMetToken_, pfMetToken_;
  const edm::EDGetTokenT<reco::VertexCollection> vertexToken_;
  const edm::EDGetTokenT<reco::TrackCollection> trackToken_;
  const edm::EDGetTokenT<std::vector<reco::CaloCluster>> layerClusterToken_;
  std::vector<edm::EDGetTokenT<std::vector<ticl::Trackster>>> tracksterTokens_;
  const edm::EDGetTokenT<reco::PFCandidateCollection> barrelCandidateToken_;
  const edm::EDGetTokenT<std::vector<TICLCandidate>> ticlToken_;
  const edm::EDGetTokenT<TruthGraph> rawGraphToken_;
  const edm::EDGetTokenT<std::vector<int>> barcodeToken_;
  const edm::EDGetTokenT<truth::Graph> graphToken_;
  const edm::EDGetTokenT<truth::LogicalGraphHitIndex> hitIndexToken_;
  std::vector<edm::EDGetTokenT<HGCRecHitCollection>> recHitTokens_;
  std::array<edm::EDGetTokenT<std::vector<unsigned int>>, kNLevels> memberToken_, eligibilityToken_;
  const edm::EDGetTokenT<std::vector<unsigned int>> assignableToken_;
  std::array<edm::EDGetTokenT<MapType>, kNWorkingPoints> candidateMapToken_;
  const edm::EDGetTokenT<MapType> truthToCandidateToken_, trackMapToken_;
  const double minParticlePt_, minJetPt_, minTrackPurity_;

  TTree* tree_;
  uint32_t run_, lumi_;
  uint64_t event_;
  float trueInteractions_, pvZ_, genZ_;
  int nVertices_;
  Kinematics gen_, candidate_, jet_, genJet_;
  std::vector<int> genPdgId_, genCharge_, candidatePdgId_, candidateCharge_, jetNeutralMultiplicity_,
      jetChargedMultiplicity_;
  std::vector<float> candidatePuppi_, jetChargedFraction_, jetNeutralHadronFraction_, jetPhotonFraction_;
  float puppiMet_, puppiMetPhi_, pfMet_, pfMetPhi_, genMet_, genMetPhi_;
  int nTracks_, nLayerClusters_;
  double sumTrackPt_, sumLayerClusterEnergy_;
  Table truth_, clusterMap_, pair_, ticl_, jetPair_;
  std::vector<int> candidateTicl_;
  int nPFTICLMismatch_, nTracksterMismatch_, nSignalStable_, nGenStable_, nGenNotInGraph_;
};

PFObjectNtuplizer::PFObjectNtuplizer(edm::ParameterSet const& cfg)
    : genParticleToken_(consumes(cfg.getParameter<edm::InputTag>("genParticles"))),
      genVertexToken_(consumes(cfg.getParameter<edm::InputTag>("genVertex"))),
      genJetToken_(consumes(cfg.getParameter<edm::InputTag>("genJets"))),
      genMetToken_(consumes(cfg.getParameter<edm::InputTag>("genMet"))),
      pileupToken_(consumes(cfg.getParameter<edm::InputTag>("pileup"))),
      candidateToken_(consumes(cfg.getParameter<edm::InputTag>("candidates"))),
      puppiToken_(consumes(cfg.getParameter<edm::InputTag>("puppi"))),
      jetToken_(consumes(cfg.getParameter<edm::InputTag>("jets"))),
      puppiMetToken_(consumes(cfg.getParameter<edm::InputTag>("puppiMet"))),
      pfMetToken_(consumes(cfg.getParameter<edm::InputTag>("pfMet"))),
      vertexToken_(consumes(cfg.getParameter<edm::InputTag>("vertices"))),
      trackToken_(consumes(cfg.getParameter<edm::InputTag>("tracks"))),
      layerClusterToken_(consumes(cfg.getParameter<edm::InputTag>("layerClusters"))),
      barrelCandidateToken_(consumes(cfg.getParameter<edm::InputTag>("barrelCandidates"))),
      ticlToken_(consumes(cfg.getParameter<edm::InputTag>("ticlCandidates"))),
      rawGraphToken_(consumes(cfg.getParameter<edm::InputTag>("rawGraph"))),
      barcodeToken_(consumes(cfg.getParameter<edm::InputTag>("genParticles"))),
      graphToken_(consumes(cfg.getParameter<edm::InputTag>("graph"))),
      hitIndexToken_(consumes(cfg.getParameter<edm::InputTag>("hitIndex"))),
      assignableToken_(consumes(edm::InputTag(cfg.getParameter<std::string>("targets"), "assignableRoots"))),
      truthToCandidateToken_(
          consumes(edm::InputTag(cfg.getParameter<std::string>("candidateAssociator"),
                                 cfg.getParameter<edm::InputTag>("ticlCandidates").label() + "TruthToReco"))),
      trackMapToken_(consumes(edm::InputTag(cfg.getParameter<std::string>("trackAssociator"),
                                            cfg.getParameter<edm::InputTag>("tracks").label() + "RecoToTruthFixed"))),
      minParticlePt_(cfg.getParameter<double>("minParticlePt")),
      minJetPt_(cfg.getParameter<double>("minJetPt")),
      minTrackPurity_(cfg.getParameter<double>("minTrackPurity")) {
  for (auto const& tag : cfg.getParameter<std::vector<edm::InputTag>>("hgcalRecHits"))
    recHitTokens_.push_back(consumes<HGCRecHitCollection>(tag));
  for (std::size_t l = 0; l < kNLevels; ++l) {
    const std::string instance = std::string("truthToRecoTargets") + kLevels[l];
    memberToken_[l] =
        consumes<std::vector<unsigned int>>(edm::InputTag(cfg.getParameter<std::string>("targets"), instance));
    eligibilityToken_[l] = consumes<std::vector<unsigned int>>(
        edm::InputTag(cfg.getParameter<std::string>("targets"), instance + "Eligibility"));
  }
  for (std::size_t w = 0; w < kNWorkingPoints; ++w)
    candidateMapToken_[w] = consumes<MapType>(
        edm::InputTag(cfg.getParameter<std::string>("candidateAssociator"),
                      cfg.getParameter<edm::InputTag>("ticlCandidates").label() + "RecoToTruth" + kWorkingPoints[w]));
  usesResource(TFileService::kSharedResource);
  edm::Service<TFileService> fs;
  fs->make<TNamed>("codeId", cfg.getParameter<std::string>("codeId").c_str());
  tree_ = fs->make<TTree>("Events", "particle-flow objects");
  tree_->Branch("run", &run_);
  tree_->Branch("lumi", &lumi_);
  tree_->Branch("event", &event_);
  tree_->Branch("nTrueInt", &trueInteractions_);
  tree_->Branch("nPV", &nVertices_);
  tree_->Branch("pvZ", &pvZ_);
  tree_->Branch("genZ", &genZ_);
  gen_.book(*tree_, "gen");
  tree_->Branch("gen_pdgId", &genPdgId_);
  tree_->Branch("gen_charge", &genCharge_);
  candidate_.book(*tree_, "pf");
  tree_->Branch("pf_pdgId", &candidatePdgId_);
  tree_->Branch("pf_charge", &candidateCharge_);
  tree_->Branch("pf_puppi", &candidatePuppi_);
  jet_.book(*tree_, "jet");
  tree_->Branch("jet_neutralMult", &jetNeutralMultiplicity_);
  tree_->Branch("jet_chargedMult", &jetChargedMultiplicity_);
  tree_->Branch("jet_chf", &jetChargedFraction_);
  tree_->Branch("jet_nhf", &jetNeutralHadronFraction_);
  tree_->Branch("jet_phf", &jetPhotonFraction_);
  genJet_.book(*tree_, "genjet");
  tree_->Branch("puppiMet", &puppiMet_);
  tree_->Branch("puppiMetPhi", &puppiMetPhi_);
  tree_->Branch("pfMet", &pfMet_);
  tree_->Branch("pfMetPhi", &pfMetPhi_);
  tree_->Branch("genMet", &genMet_);
  tree_->Branch("genMetPhi", &genMetPhi_);
  tree_->Branch("chk_nTracks", &nTracks_);
  tree_->Branch("chk_sumTrackPt", &sumTrackPt_);
  tree_->Branch("chk_nLayerClusters", &nLayerClusters_);
  tree_->Branch("chk_sumLCEnergy", &sumLayerClusterEnergy_);

  tree_->Branch("pf_ticl", &candidateTicl_);
  // level: index in kLevels. failed: the selector cuts that the particle fails (pT > 1 GeV, |eta| < 4). gen: row of the
  // generator particle in genParticles, -1 if it has none.
  truth_.book(*tree_,
              "tp",
              {"level",
               "id",
               "pt",
               "eta",
               "phi",
               "energy",
               "pdgId",
               "charge",
               "class",
               "failed",
               "caloEta",
               "rawE",
               "simE",
               "lcE",
               "usableE",
               "gen"});
  // tp: row in the tp table. lc: index of the layer cluster. tc: row in the tc table. sharedLC: raw energy in GeV.
  // size, lcE, x, y, z: cells, energy and position of the layer cluster. cand: its part in TICL candidates.
  // stage: bit i is set if trackster collection i of the configuration contains it.
  // usable: not a silicon layer cluster with one cell. TICL builds no trackster from those.
  clusterMap_.book(*tree_, "lt", {"lc", "tp", "energy", "size", "lcE", "x", "y", "z", "cand", "stage", "usable"});
  pair_.book(*tree_, "pair", {"tp", "tc", "fracLC", "sharedLC", "fracHit", "scoreHit", "fracUsable"});
  // calo<k>, score<k>: graph particle of the calorimeter part and its score for working point k. track, trackPurity:
  // graph particle of the track. <x>Tp<l>: row of the particle in the tp table for level l, -1 if it is not at or below
  // a signal member, -2 if it is above a member. The bits are those of truth::candidate::classifyCandidate for
  // AdaptiveNominal at caloBoundary.
  ticl_.book(
      *tree_, "tc", {"pt",      "eta",      "phi",        "energy",       "rawE",       "lcE",         "pdgId",
                     "charge",  "class",    "nTs",        "hasTrack",     "pf",         "calo0",       "score0",
                     "calo1",   "score1",   "calo2",      "score2",       "track",      "trackPurity", "caloTp0",
                     "caloTp1", "trackTp0", "trackTp1",   "leadingShare", "associated", "dominated",   "levelCandidate",
                     "pileup",  "merged",   "pidCorrect", "identity"});
  jetPair_.book(*tree_, "jg", {"jet", "genjet", "pt"});
  for (auto const& tag : cfg.getParameter<std::vector<edm::InputTag>>("tracksters"))
    tracksterTokens_.push_back(consumes<std::vector<ticl::Trackster>>(tag));
  tree_->Branch("chk_nPFTICLMismatch", &nPFTICLMismatch_);
  tree_->Branch("chk_nTracksterMismatch", &nTracksterMismatch_);
  tree_->Branch("chk_nSignalStable", &nSignalStable_);
  tree_->Branch("chk_nGenStable", &nGenStable_);
  tree_->Branch("chk_nGenNotInGraph", &nGenNotInGraph_);
}

namespace {
  // False for a silicon layer cluster with one cell, which both TICL versions reject before the pattern recognition.
  bool usableCluster(reco::CaloCluster const& cluster) {
    const auto det = cluster.hitsAndFractions().front().first.det();
    return cluster.size() > 1 || (det != DetId::HGCalEE && det != DetId::HGCalHSi);
  }
}  // namespace

void PFObjectNtuplizer::fillTruth(edm::Event const& event, std::vector<int> const& storedGenJet) {
  for (auto* t : {&truth_, &clusterMap_, &pair_, &ticl_, &jetPair_})
    t->clear();
  auto const& graph = event.get(graphToken_);
  auto const& rawGraph = event.get(rawGraphToken_);
  auto const& hitIndex = event.get(hitIndexToken_);
  const uint32_t nParticles = graph.nParticles();

  // Generator particles of the signal: graph particle to genParticles row, by barcode.
  auto const& genParticles = event.get(genParticleToken_);
  auto const& barcodes = event.get(barcodeToken_);
  std::unordered_map<int, int> rowOfBarcode;
  for (std::size_t i = 0; i < barcodes.size(); ++i)
    rowOfBarcode.emplace(barcodes[i], i);
  auto genRow = [&](uint32_t id) {
    auto const& data = graph.particles()[id];
    if (!data.isSignal() || !data.hasGen())
      return -1;
    const auto it = rowOfBarcode.find(static_cast<int>(rawGraph.nodeRef(data.genNode).key()));
    return it == rowOfBarcode.end() ? -1 : it->second;
  };
  // Control counters of the stable signal particles with |eta| < 3 and pT > 1 GeV.
  nSignalStable_ = nGenStable_ = nGenNotInGraph_ = 0;
  std::vector<char> inGraph(genParticles.size(), 0);
  for (uint32_t id = 0; id < nParticles; ++id) {
    auto const& data = graph.particles()[id];
    if (data.isSignal() && data.hasGen() && data.status == 1) {
      nSignalStable_ += std::abs(data.momentum.eta()) < 3. && data.momentum.pt() > 1.;
      if (const int row = genRow(id); row >= 0)
        inGraph[row] = 1;
    }
  }
  for (std::size_t i = 0; i < genParticles.size(); ++i)
    if (genParticles[i].status() == 1 && std::abs(genParticles[i].eta()) < 3. && genParticles[i].pt() > 1.) {
      ++nGenStable_;
      nGenNotInGraph_ += !inGraph[i];
    }

  // Simulated and rechit energy of every HGCAL cell.
  std::unordered_map<uint32_t, std::pair<float, float>> cells;
  for (auto const& token : recHitTokens_)
    for (auto const& hit : event.get(token))
      cells[hit.id().rawId()].second = hit.energy();
  for (uint32_t id = 0; id < hitIndex.nParticles(); ++id)
    for (auto const& hit : hitIndex.directHits(truth::HitChannel::Calo, id))
      if (const auto it = cells.find(hit.detId); it != cells.end())
        it->second.first += hit.energy;

  // The layer clusters of every HGCAL cell, with the fraction of the cell in each.
  auto const& layerClusters = event.get(layerClusterToken_);
  std::unordered_map<uint32_t, std::vector<std::pair<uint32_t, float>>> clustersOfCell;
  for (uint32_t lc = 0; lc < layerClusters.size(); ++lc)
    for (auto const& [detId, fraction] : layerClusters[lc].hitsAndFractions())
      if (fraction > 0.f && isHGCal(detId.rawId()))
        clustersOfCell[detId.rawId()].emplace_back(lc, fraction);

  // The TICL candidates of every layer cluster, with the part of the layer cluster in the tracksters of each.
  auto const& ticl = event.get(ticlToken_);
  std::vector<std::vector<std::pair<uint32_t, float>>> candidatesOfCluster(layerClusters.size());
  std::vector<double> clusterEnergyOfCandidate(ticl.size(), 0.);
  for (uint32_t c = 0; c < ticl.size(); ++c) {
    std::map<uint32_t, float> weight;
    for (auto const& t : ticl[c].tracksters())
      if (t.isNonnull())
        for (std::size_t k = 0; k < t->vertices().size(); ++k)
          weight[t->vertices(k)] += 1.f / std::max(1.f, float(t->vertex_multiplicity(k)));
    for (auto const& [lc, w] : weight) {
      const float part = std::min(1.f, w);
      candidatesOfCluster.at(lc).emplace_back(c, part);
      clusterEnergyOfCandidate[c] += part * layerClusters[lc].energy();
    }
  }

  std::vector<unsigned int> stageOfCluster(layerClusters.size(), 0);
  for (std::size_t k = 0; k < tracksterTokens_.size(); ++k)
    for (auto const& t : event.get(tracksterTokens_[k]))
      for (const unsigned int lc : t.vertices())
        stageOfCluster.at(lc) |= 1u << k;

  // The members of the levels.
  truth::SubgraphHitView hits(hitIndex);
  const std::vector<double> caloEta = truth::caloEntryEtas(graph);
  std::array<std::vector<unsigned int> const*, kNLevels> members;
  std::array<int, kNLevels> firstRow{};
  std::vector<LevelProjection> projection;
  std::vector<int> genOfMember;
  std::vector<truth::candidate::ParticleClass> dominanceClass;
  auto const& truthToCandidate = event.get(truthToCandidateToken_).getMap();
  int nRows = 0;
  for (std::size_t l = 0; l < kNLevels; ++l) {
    members[l] = &event.get(memberToken_[l]);
    auto const& eligibility = event.get(eligibilityToken_[l]);
    firstRow[l] = nRows;
    projection.emplace_back(graph, *members[l]);
    for (std::size_t m = 0; m < members[l]->size(); ++m) {
      const uint32_t id = (*members[l])[m];
      auto const& data = graph.particles()[id];
      const float charge = graph.particle(id).charge();
      const auto cls = truth::candidate::truthClass(data.pdgId, charge);
      double raw = 0., sim = 0., inClusters = 0.;
      std::map<uint32_t, double> energyInCluster;
      for (auto const& hit : hits.subgraphHits(truth::HitChannel::Calo, id)) {
        if (!isHGCal(hit.detId))
          continue;
        sim += hit.energy;
        if (const auto it = cells.find(hit.detId); it != cells.end() && it->second.first > 0.f) {
          const double energy = hit.energy / it->second.first * it->second.second;
          raw += energy;
          if (const auto lcs = clustersOfCell.find(hit.detId); lcs != clustersOfCell.end())
            for (auto const& [lc, fraction] : lcs->second)
              energyInCluster[lc] += fraction * energy;
        }
      }
      std::map<uint32_t, double> sharedWithCandidate, usableWithCandidate;
      double usable = 0.;
      for (auto const& [lc, energy] : energyInCluster) {
        inClusters += energy;
        const bool isUsable = usableCluster(layerClusters[lc]);
        usable += isUsable ? energy : 0.;
        float inCandidates = 0.f;
        for (auto const& [c, part] : candidatesOfCluster[lc]) {
          sharedWithCandidate[c] += part * energy;
          usableWithCandidate[c] += isUsable ? part * energy : 0.;
          inCandidates += part;
        }
        auto const& cluster = layerClusters[lc];
        clusterMap_.add({float(lc),
                         float(nRows),
                         float(energy),
                         float(cluster.size()),
                         float(cluster.energy()),
                         float(cluster.x()),
                         float(cluster.y()),
                         float(cluster.z()),
                         inCandidates,
                         float(stageOfCluster[lc]),
                         float(isUsable)});
      }
      const bool hasDirection = data.momentum.pt() > 0.;
      const int gen = genRow(id);
      truth_.add({float(l),
                  float(id),
                  float(data.momentum.pt()),
                  hasDirection ? float(data.momentum.eta()) : -99.f,
                  hasDirection ? float(data.momentum.phi()) : -99.f,
                  float(data.momentum.energy()),
                  float(data.pdgId),
                  charge,
                  float(cls),
                  float(eligibility.at(m)),
                  float(caloEta[id]),
                  float(raw),
                  float(sim),
                  float(inClusters),
                  float(usable),
                  float(gen)});
      if (l == 0)
        genOfMember.push_back(gen);
      else
        dominanceClass.push_back(cls);
      std::map<uint32_t, std::pair<float, float>> byHits;
      if (id < truthToCandidate.size())
        for (auto const& match : truthToCandidate[id]) {
          byHits[match.index()] = {match.sharedEnergy(), match.score()};
          sharedWithCandidate.emplace(match.index(), 0.);
        }
      for (auto const& [c, shared] : sharedWithCandidate) {
        const auto it = byHits.find(c);
        pair_.add({float(nRows),
                   float(c),
                   inClusters > 0. ? float(shared / inClusters) : 0.f,
                   float(shared),
                   it != byHits.end() ? it->second.first : 0.f,
                   it != byHits.end() ? it->second.second : 1.f,
                   usable > 0. ? float(usableWithCandidate[c] / usable) : 0.f});
      }
      ++nRows;
    }
  }
  auto rowOf = [&](std::size_t l, uint32_t id) {
    const uint32_t slot = projection[l].memberSlot(id);
    return slot != LevelProjection::kNoMember ? firstRow[l] + int(slot) : (projection[l].isAbove(id) ? -2 : -1);
  };

  // The particle of every track: the first entry of its row, if it is assignable and has enough of the hits.
  const auto tracks = event.getHandle(trackToken_);
  auto const& trackMap = event.get(trackMapToken_).getMap();
  std::vector<char> assignable(nParticles, 0);
  for (const unsigned int id : event.get(assignableToken_))
    assignable.at(id) = 1;
  auto trackTruth = [&](unsigned int key) -> std::pair<uint32_t, float> {
    if (key >= trackMap.size() || trackMap[key].empty())
      return {kNone, 0.f};
    auto const& best = trackMap[key][0];
    const float purity = 1.f - best.score();
    return {purity >= minTrackPurity_ && assignable.at(best.index()) ? best.index() : kNone, purity};
  };

  // TICL candidates. pfTICL makes one particle-flow candidate per TICL candidate, in order, after the barrel ones.
  auto const& pf = event.get(candidateToken_);
  const std::size_t nBarrel = event.get(barrelCandidateToken_).size();
  std::array<MapType const*, kNWorkingPoints> maps;
  for (std::size_t w = 0; w < kNWorkingPoints; ++w)
    maps[w] = &event.get(candidateMapToken_[w]);
  nPFTICLMismatch_ = std::abs(int(pf.size()) - int(nBarrel + ticl.size()));
  nTracksterMismatch_ = 0;
  // The row of genParticles of the stable signal particle of each TICL candidate, -1 if it has none.
  std::vector<int> genOfTicl(ticl.size(), -1);
  const truth::candidate::DominanceConfig dominance{dominanceClass, 0.5};
  std::vector<truth::candidate::RowMatch> reference;
  for (std::size_t c = 0; c < ticl.size(); ++c) {
    auto const& cand = ticl[c];
    const std::size_t iPF = nBarrel + c;
    if (iPF < pf.size() && std::abs(cand.pdgId()) != 13 && std::abs(pf[iPF].pdgId()) != 13 &&
        std::abs(pf[iPF].pdgId()) != 11 &&
        (pf[iPF].charge() != cand.charge() ||
         std::abs(pf[iPF].energy() - cand.energy()) > 1e-3 * std::max(1., cand.energy())))
      ++nPFTICLMismatch_;
    int nTracksters = 0;
    for (auto const& t : cand.tracksters()) {
      if (t.isNull())
        continue;
      ++nTracksters;
      double sum = 0.;
      for (std::size_t k = 0; k < t->vertices().size(); ++k)
        if (t->vertices(k) < layerClusters.size())
          sum += layerClusters[t->vertices(k)].energy() / std::max(1.f, float(t->vertex_multiplicity(k)));
      nTracksterMismatch_ += std::abs(sum - t->raw_energy()) > 1e-2 * std::max(1.f, t->raw_energy());
    }

    std::array<uint32_t, kNWorkingPoints> calo;
    std::array<float, kNWorkingPoints> score;
    for (std::size_t w = 0; w < kNWorkingPoints; ++w) {
      auto const& map = maps[w]->getMap();
      const bool matched = c < map.size() && !map[c].empty();
      calo[w] = matched ? map[c][0].index() : kNone;
      score[w] = matched ? map[c][0].score() : 1.f;
    }
    reference.clear();
    if (auto const& map = maps[0]->getMap(); c < map.size())
      for (auto const& match : map[c])
        reference.push_back({match.index(), match.sharedEnergy()});
    uint32_t track = kNone;
    float purity = 0.f;
    const auto ptr = cand.trackPtr();
    const bool hasTrack = ptr.isNonnull();
    if (hasTrack && ptr.id() == tracks.id())
      std::tie(track, purity) = trackTruth(ptr.key());
    const double leading = truth::candidate::leadingShare(projection[1], reference, nTracksters > 0, track);
    const auto cls = truth::candidate::candidateClass(cand.pdgId());
    const auto out = truth::candidate::classifyCandidate(graph,
                                                         projection[1],
                                                         dominance,
                                                         {.candidateClass = cls,
                                                          .hasTrackster = nTracksters > 0,
                                                          .caloIdentity = calo[2],
                                                          .caloScore = score[2],
                                                          .hasTrack = hasTrack,
                                                          .trackParticle = track,
                                                          .trackPurity = purity,
                                                          .leadingShare = leading});
    auto asFloat = [](uint32_t id) { return id == kNone ? -1.f : float(id); };
    ticl_.add({float(cand.pt()),
               float(cand.eta()),
               float(cand.phi()),
               float(cand.energy()),
               float(cand.rawEnergy()),
               float(clusterEnergyOfCandidate[c]),
               float(cand.pdgId()),
               float(cand.charge()),
               float(cls),
               float(nTracksters),
               float(hasTrack),
               float(iPF),
               asFloat(calo[0]),
               score[0],
               asFloat(calo[1]),
               score[1],
               asFloat(calo[2]),
               score[2],
               asFloat(track),
               purity,
               float(rowOf(0, calo[2])),
               float(rowOf(1, calo[2])),
               float(rowOf(0, track)),
               float(rowOf(1, track)),
               float(leading),
               float(out.associated),
               float(out.dominated),
               float(out.hasLevelCandidate),
               float(out.pileup),
               float(out.merged),
               float(out.pidCorrect),
               float(out.identityBin)});

    // The stable particle of the candidate: that of its track, else the one that owns most of its energy. A candidate
    // of a pile-up particle has none.
    if (hasTrack) {
      if (const uint32_t slot = projection[0].memberSlot(track); slot != LevelProjection::kNoMember)
        genOfTicl[c] = genOfMember[slot];
    } else if (calo[2] != kNone && graph.particles()[calo[2]].isSignal()) {
      std::map<uint32_t, double> shared;
      for (auto const& match : reference)
        if (const uint32_t slot = projection[0].memberSlot(match.particle); slot != LevelProjection::kNoMember)
          shared[slot] = std::max(shared[slot], double(match.sharedEnergy));
      const auto best = std::max_element(
          shared.begin(), shared.end(), [](auto const& a, auto const& b) { return a.second < b.second; });
      if (best != shared.end())
        genOfTicl[c] = genOfMember[best->first];
    }
  }

  // Jets: the PUPPI-weighted pT of the constituents of each jet, by the generator jet of their stable particle. A
  // neutral barrel candidate has no truth particle here and adds nothing.
  std::vector<int> genJetOfParticle(genParticles.size(), -1);
  auto const& genJets = event.get(genJetToken_);
  for (std::size_t j = 0; j < genJets.size(); ++j)
    for (unsigned int d = 0; d < genJets[j].numberOfDaughters(); ++d)
      genJetOfParticle.at(genJets[j].daughterPtr(d).key()) = storedGenJet[j];
  auto const& puppi = event.get(puppiToken_);
  const auto pfHandle = event.getHandle(candidateToken_);
  int row = -1;
  for (auto const& jet : event.get(jetToken_)) {
    if (jet.pt() < minJetPt_)
      continue;
    ++row;
    std::map<int, double> sum;
    for (unsigned int d = 0; d < jet.numberOfDaughters(); ++d) {
      const auto key = jet.daughterPtr(d).key();
      auto const& c = pf.at(key);
      int gen = -1;
      if (key >= nBarrel && key - nBarrel < ticl.size()) {
        gen = genOfTicl[key - nBarrel];
      } else if (c.charge() != 0 && c.trackRef().isNonnull() && c.trackRef().id() == tracks.id()) {
        const uint32_t slot = projection[0].memberSlot(trackTruth(c.trackRef().key()).first);
        if (slot != LevelProjection::kNoMember)
          gen = genOfMember[slot];
      }
      if (gen >= 0 && genJetOfParticle[gen] >= 0)
        sum[genJetOfParticle[gen]] += c.pt() * puppi[reco::PFCandidateRef(pfHandle, key)];
    }
    for (auto const& [genJet, pt] : sum)
      jetPair_.add({float(row), float(genJet), float(pt)});
  }
}

void PFObjectNtuplizer::analyze(edm::Event const& event, edm::EventSetup const&) {
  run_ = event.id().run();
  lumi_ = event.id().luminosityBlock();
  event_ = event.id().event();

  trueInteractions_ = 0.f;
  for (auto const& info : event.get(pileupToken_))
    if (info.getBunchCrossing() == 0)
      trueInteractions_ = info.getTrueNumInteractions();
  auto const& vertices = event.get(vertexToken_);
  nVertices_ = vertices.size();
  pvZ_ = vertices.empty() ? -999.f : vertices.front().z();
  genZ_ = event.get(genVertexToken_).z();

  for (auto* k : {&gen_, &candidate_, &jet_, &genJet_})
    k->clear();
  for (auto* v : {&genPdgId_,
                  &genCharge_,
                  &candidatePdgId_,
                  &candidateCharge_,
                  &jetNeutralMultiplicity_,
                  &jetChargedMultiplicity_,
                  &candidateTicl_})
    v->clear();
  for (auto* v : {&candidatePuppi_, &jetChargedFraction_, &jetNeutralHadronFraction_, &jetPhotonFraction_})
    v->clear();

  for (auto const& p : event.get(genParticleToken_)) {
    if (p.status() != 1 || isNeutrino(p.pdgId()) || p.pt() < minParticlePt_)
      continue;
    gen_.add(p);
    genPdgId_.push_back(p.pdgId());
    genCharge_.push_back(p.charge());
  }

  const auto candidates = event.getHandle(candidateToken_);
  auto const& puppi = event.get(puppiToken_);
  const unsigned int nBarrel = event.get(barrelCandidateToken_).size();
  for (unsigned int i = 0; i < candidates->size(); ++i) {
    auto const& c = (*candidates)[i];
    if (c.pt() < minParticlePt_)
      continue;
    candidate_.add(c);
    candidatePdgId_.push_back(c.pdgId());
    candidateCharge_.push_back(c.charge());
    candidatePuppi_.push_back(puppi[reco::PFCandidateRef(candidates, i)]);
    candidateTicl_.push_back(i >= nBarrel ? int(i - nBarrel) : -1);
  }

  for (auto const& j : event.get(jetToken_)) {
    if (j.pt() < minJetPt_)
      continue;
    jet_.add(j);
    jetNeutralMultiplicity_.push_back(j.neutralMultiplicity());
    jetChargedMultiplicity_.push_back(j.chargedMultiplicity());
    jetChargedFraction_.push_back(j.chargedHadronEnergyFraction());
    jetNeutralHadronFraction_.push_back(j.neutralHadronEnergyFraction());
    jetPhotonFraction_.push_back(j.photonEnergyFraction());
  }
  // The row of each generator jet in the genjet table, -1 if it is not stored.
  std::vector<int> storedGenJet;
  for (auto const& j : event.get(genJetToken_)) {
    storedGenJet.push_back(j.pt() >= minJetPt_ ? int(genJet_.pt.size()) : -1);
    if (j.pt() >= minJetPt_)
      genJet_.add(j);
  }

  auto const& puppiMet = event.get(puppiMetToken_).at(0);
  puppiMet_ = puppiMet.pt();
  puppiMetPhi_ = puppiMet.phi();
  auto const& pfMet = event.get(pfMetToken_).at(0);
  pfMet_ = pfMet.pt();
  pfMetPhi_ = pfMet.phi();
  auto const& genMet = event.get(genMetToken_).at(0);
  genMet_ = genMet.pt();
  genMetPhi_ = genMet.phi();

  auto const& tracks = event.get(trackToken_);
  nTracks_ = tracks.size();
  sumTrackPt_ = 0.;
  for (auto const& t : tracks)
    sumTrackPt_ += t.pt();
  auto const& layerClusters = event.get(layerClusterToken_);
  nLayerClusters_ = layerClusters.size();
  sumLayerClusterEnergy_ = 0.;
  for (auto const& lc : layerClusters)
    sumLayerClusterEnergy_ += lc.energy();

  fillTruth(event, storedGenJet);

  tree_->Fill();
}

void PFObjectNtuplizer::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
  edm::ParameterSetDescription desc;
  desc.add<edm::InputTag>("genParticles", edm::InputTag("genParticles"));
  desc.add<edm::InputTag>("genVertex", edm::InputTag("genParticles", "xyz0"));
  desc.add<edm::InputTag>("genJets", edm::InputTag("ak4GenJetsNoNu"));
  desc.add<edm::InputTag>("genMet", edm::InputTag("genMetTrue"));
  desc.add<edm::InputTag>("pileup", edm::InputTag("addPileupInfo"));
  desc.add<edm::InputTag>("candidates", edm::InputTag("particleFlow"));
  desc.add<edm::InputTag>("puppi", edm::InputTag("puppi"));
  desc.add<edm::InputTag>("jets", edm::InputTag("ak4PFJetsPuppi"));
  desc.add<edm::InputTag>("puppiMet", edm::InputTag("pfMetPuppi"));
  desc.add<edm::InputTag>("pfMet", edm::InputTag("pfMet"));
  desc.add<edm::InputTag>("vertices", edm::InputTag("offlinePrimaryVertices"));
  desc.add<edm::InputTag>("tracks", edm::InputTag("generalTracks"));
  desc.add<edm::InputTag>("layerClusters", edm::InputTag("hgcalMergeLayerClusters"));
  desc.add<std::vector<edm::InputTag>>("tracksters", {})
      ->setComment("Trackster collections on layerClusters, for the bits of lt_stage");
  desc.add<edm::InputTag>("barrelCandidates", edm::InputTag("particleFlowTmpBarrel"));
  desc.add<edm::InputTag>("ticlCandidates", edm::InputTag("ticlCandidate"));
  desc.add<edm::InputTag>("rawGraph", edm::InputTag("mix"));
  desc.add<edm::InputTag>("graph", edm::InputTag("truthLogicalGraphProducer"));
  desc.add<edm::InputTag>("hitIndex", edm::InputTag("truthLogicalGraphHitIndexProducer"));
  desc.add<std::vector<edm::InputTag>>("hgcalRecHits",
                                       {edm::InputTag("HGCalRecHit", "HGCEERecHits"),
                                        edm::InputTag("HGCalRecHit", "HGCHEFRecHits"),
                                        edm::InputTag("HGCalRecHit", "HGCHEBRecHits")});
  desc.add<std::string>("targets", "truthBranchTargets");
  desc.add<std::string>("candidateAssociator", "truthBranchCandidateAssociators");
  desc.add<std::string>("trackAssociator", "allTrackToTruthBranchAssociators");
  desc.add<double>("minTrackPurity", 0.75);
  desc.add<double>("minParticlePt", 0.5);
  desc.add<double>("minJetPt", 3.);
  desc.add<std::string>("codeId", "");
  descriptions.addWithDefaultLabel(desc);
}

DEFINE_FWK_MODULE(PFObjectNtuplizer);

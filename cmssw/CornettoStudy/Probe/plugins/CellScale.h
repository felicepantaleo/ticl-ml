#ifndef CornettoStudy_Probe_CellScale_h
#define CornettoStudy_Probe_CellScale_h

// Study code, not for integration. Factor from the simulated to the calibrated energy of each HGCAL cell: the rechit
// energy over the simulated energy of all particles at the calorimeter boundary. The simulated energy of a hit is the
// energy in the sensor, and its ratio to the shower energy changes with the layer and the sensor type (see README.md).
// So a sum over layers needs this factor. Without rechit collections the factor is 1 for every cell. A cell
// without a rechit has factor 0.

#include <cstdint>
#include <unordered_map>
#include <vector>

#include "DataFormats/DetId/interface/DetId.h"
#include "DataFormats/HGCRecHit/interface/HGCRecHitCollections.h"
#include "FWCore/Framework/interface/ConsumesCollector.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include "SimDataFormats/TruthInfo/interface/Graph.h"
#include "SimDataFormats/TruthInfo/interface/LogicalGraphHitIndex.h"

namespace studyprobe {
  class CellScale {
  public:
    CellScale(const std::vector<edm::InputTag>& recHits, edm::ConsumesCollector iC) {
      for (auto const& tag : recHits)
        tokens_.push_back(iC.consumes<HGCRecHitCollection>(tag));
    }

    void setEvent(const edm::Event& event, const truth::Graph& graph, const truth::LogicalGraphHitIndex& index) {
      factor_.clear();
      if (tokens_.empty())
        return;
      std::unordered_map<uint32_t, double> simulated;
      std::vector<truth::LogicalGraphHitIndex::Hit> hits;
      for (unsigned int p = 0; p < graph.particles().size(); ++p) {
        if (!graph.particles()[p].isAtLevel(truth::LevelFlag::CaloBoundary))
          continue;
        hits.clear();
        index.appendSubgraphHits(truth::HitChannel::Calo, p, hits);
        for (auto const& hit : hits)
          if (hit.energy > 0.f)
            simulated[hit.detId] += hit.energy;
      }
      for (auto const& token : tokens_)
        for (auto const& recHit : event.get(token))
          if (auto it = simulated.find(recHit.id().rawId()); it != simulated.end())
            factor_[it->first] = recHit.energy() / it->second;
    }

    float operator()(uint32_t detId) const {
      if (tokens_.empty())
        return 1.f;
      auto it = factor_.find(detId);
      return it == factor_.end() ? 0.f : it->second;
    }

  private:
    std::vector<edm::EDGetTokenT<HGCRecHitCollection>> tokens_;
    std::unordered_map<uint32_t, float> factor_;
  };
}  // namespace studyprobe

#endif

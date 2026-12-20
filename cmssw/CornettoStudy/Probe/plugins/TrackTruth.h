#ifndef CornettoStudy_Probe_TrackTruth_h
#define CornettoStudy_Probe_TrackTruth_h

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "SimDataFormats/TruthInfo/interface/Graph.h"
#include "SimDataFormats/TruthInfo/interface/LogicalGraphHitIndex.h"

namespace studyprobe {
  struct TrackMatch {
    int particle = -1;
    float score = 1.f;
  };

  // The truth particle of a track: the smallest score among the particles that have tracker hits of their own. An
  // ancestor holds the hits of all its descendants, so its score is never larger. At equal scores the descendant wins.
  template <typename Row>
  TrackMatch trackParticle(Row const& row,
                           truth::Graph const& graph,
                           truth::LogicalGraphHitIndex const& index,
                           std::size_t nParticles) {
    constexpr float kSameScore = 1e-6f;
    auto isAncestor = [&](int a, uint32_t p) {
      const auto ancestors = graph.particle(p).ancestors();
      return std::any_of(
          ancestors.begin(), ancestors.end(), [&](auto const& q) { return static_cast<int>(q.id()) == a; });
    };
    TrackMatch match;
    for (auto const& element : row) {
      if (element.index() >= nParticles || index.directHits(truth::HitChannel::Tracker, element.index()).empty())
        continue;
      if (match.particle >= 0) {
        const float difference = element.score() - match.score;
        if (difference > kSameScore || (difference >= -kSameScore && !isAncestor(match.particle, element.index())))
          continue;
      }
      match = {static_cast<int>(element.index()), element.score()};
    }
    return match;
  }
}  // namespace studyprobe

#endif

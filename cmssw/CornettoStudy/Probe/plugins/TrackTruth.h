#ifndef CornettoStudy_Probe_TrackTruth_h
#define CornettoStudy_Probe_TrackTruth_h

#include <cstddef>

#include "SimDataFormats/TruthInfo/interface/LogicalGraphHitIndex.h"

namespace studyprobe {
  struct TrackMatch {
    int particle = -1;
    float score = 1.f;
  };

  // The truth particle of a track: the smallest score among the particles that have tracker hits of their own. An
  // ancestor holds the hits of all its descendants, so its score is never larger: it is not the particle of the track.
  template <typename Row>
  TrackMatch trackParticle(Row const& row, truth::LogicalGraphHitIndex const& index, std::size_t nParticles) {
    TrackMatch match;
    for (auto const& element : row) {
      if (element.index() >= nParticles || (match.particle >= 0 && element.score() >= match.score) ||
          index.directHits(truth::HitChannel::Tracker, element.index()).empty())
        continue;
      match = {static_cast<int>(element.index()), element.score()};
    }
    return match;
  }
}  // namespace studyprobe

#endif

#pragma once

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

// Rank zero and the single-node Linux driver share CLOCK_MONOTONIC.
// These are boundaries, not extra durations to add to the update timers.
namespace bootlab_call
{
using NS = long long;
inline NS now()
{
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
    std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline bool timed()
{
  const char *v = std::getenv("BOOTLAB_STAGE_TIMING");
  return v && !std::strcmp(v, "1");
}

inline bool recording = false;
inline std::vector<std::pair<const char *, NS>> events;

inline void mark(const char *name)
{
  if(recording) events.emplace_back(name, now());
}

inline void start(bool root)
{
  events.clear();
  recording = root && timed();
  mark("begin");
}

inline void report()
{
  if(!recording) return;
  mark("end");
  std::ostringstream s;
  s << "BOOTLAB_CALL_NS {";
  for(size_t i=0; i<events.size(); ++i)
    s << (i ? ",\"" : "\"") << events[i].first << "\":" << events[i].second;
  s << "}\n";
  std::cerr << s.str();
  recording = false;
}

// Construct before Environment and destroy after it, including MPI_Finalize.
struct Lifetime
{
  NS entry = now(), initialized = 0, ready = 0, finish = 0;
  bool root = false;

  ~Lifetime()
  {
    if(root && timed() && finish)
      std::cerr << "BOOTLAB_LIFETIME_NS {\"entry\":" << entry
                << ",\"initialized\":" << initialized << ",\"ready\":" << ready
                << ",\"finish\":" << finish << ",\"exit\":" << now() << "}\n";
  }
};
}

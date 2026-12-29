#pragma once

#include "call_timer.hxx"
#include <El.hpp>
#include <boost/optional.hpp>
#include <array>
#include <filesystem>
#include <stdexcept>
#include <vector>

namespace bootlab_session
{
// Only the state serialized by the standard binary checkpoint crosses calls.
// No Elemental grid, view, SDP, factorization, or BFGS history survives here.
struct Snapshot
{
  std::vector<size_t> indices;
  std::vector<std::array<El::Int,8>> layout;
  std::vector<El::BigFloat> values;
  int64_t generation = 0;
  boost::optional<int64_t> backup;
  bool valid = false;

  template<class Solver, class Info>
  void transfer(Solver &s, const Info &info, bool save)
  {
    if(save)
      {
        valid = false;
        indices = info.block_indices;
        generation = s.current_generation;
        backup = s.backup_generation;
        layout.clear();
        // Keep allocated GMP limbs, including when replacing a previous snapshot.
      }
    else if(!valid || indices != info.block_indices)
      throw std::runtime_error("resident block assignment changed");
    size_t pos = 0, index = 0;
    auto blocks = [&](auto &collection)
    {
      for(auto &b : collection.blocks)
        {
          std::array<El::Int,8> shape{b.Height(), b.Width(), b.LocalHeight(), b.LocalWidth(),
                                      b.ColStride(), b.RowStride(), b.ColShift(), b.RowShift()};
          if(save) layout.push_back(shape);
          else if(layout.at(index++) != shape)
            throw std::runtime_error("resident distribution changed");
          for(El::Int col=0; col<b.LocalWidth(); ++col)
            for(El::Int row=0; row<b.LocalHeight(); ++row)
              {
                if(!save) b.SetLocal(row, col, values.at(pos));
                else if(pos == values.size()) values.emplace_back(b.LockedMatrix()(row,col));
                else values[pos] = b.LockedMatrix()(row,col);
                ++pos;
              }
        }
    };
    blocks(s.x);
    blocks(s.X);
    blocks(s.y);
    blocks(s.Y);
    if(save)
      {
        values.resize(pos);
        valid = true;
      }
    else
      {
        if(index != layout.size() || pos != values.size())
          throw std::runtime_error("resident checkpoint size changed");
        s.current_generation = generation;
        s.backup_generation = backup;
      }
  }
};

inline Snapshot snapshot;
inline bool use_state = false, defer_matrices = false, interactive = false;
inline std::filesystem::path directory;

template<class Solver, class Info>
bool restore(Solver &s, const Info &info)
{
  if(!use_state || !snapshot.valid) return false;
  snapshot.transfer(s, info, false);
  return true;
}
}

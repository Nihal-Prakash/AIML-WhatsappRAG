#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

class VectorStore {
private:
  std::size_t dim_;
  std::vector<float> embeddings_;

public:
  std::size_t dim() const { return dim_; }
  explicit VectorStore(std::size_t dim, std::size_t reserve_vector = 0)
      : dim_(dim) {
    if (dim_ == 0)
      throw std::invalid_argument("dimension must be > 0");
    embeddings_.reserve(reserve_vector * dim_);
  }

  std::size_t size() const { return embeddings_.size() / dim_; }
  void add(const std::vector<float> &embedding) {
    if (embedding.size() != dim_)
      throw std::invalid_argument("embedding dimension mismatch\n");
    embeddings_.insert(embeddings_.end(), embedding.begin(), embedding.end());
  }
  void add_packed(const char *data, std::size_t bytes) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    if (bytes % sizeof(float) || (bytes / sizeof(float)) % dim_)
      throw std::invalid_argument("packed embedding dimension mismatch");
    const auto start = embeddings_.size();
    embeddings_.resize(start + bytes / sizeof(float));
    if (!bytes)
      return;
    auto *dest = reinterpret_cast<char *>(embeddings_.data() + start);
    std::memcpy(dest, data, bytes);
    const uint32_t one = 1;
    if (*reinterpret_cast<const char *>(&one) != 1)
      for (size_t i = 0; i < bytes; i += 4)
        std::reverse(dest + i, dest + i + 4);
  }

  std::vector<std::pair<std::size_t, float>>
  search(const std::vector<float> &query, float threshold) const {
    if (query.size() != dim_)
      throw std::invalid_argument("query dimension mismatch");
    if (!std::isfinite(threshold) || threshold < -1.0f || threshold > 1.0f)
      throw std::invalid_argument("threshold must be finite and within [-1, 1]");
    double norm = 0.0;
    for (float x : query) {
      if (!std::isfinite(x))
        throw std::invalid_argument("query embedding must be finite");
      norm += double(x) * x;
    }
    if (std::abs(norm - 1.0) > 1e-3)
      throw std::invalid_argument("query embedding must be L2 normalized");

    std::vector<std::pair<std::size_t, float>> results;
    for (std::size_t i = 0; i < size(); ++i) {
      const float *candidate = embeddings_.data() + i * dim_;
      float score = 0.0f;
      for (std::size_t j = 0; j < dim_; ++j)
        score += query[j] * candidate[j];
      if (score >= threshold)
        results.emplace_back(i, score);
    }
    std::sort(results.begin(), results.end(), [](const auto &a, const auto &b) {
      return a.second > b.second || (a.second == b.second && a.first < b.first);
    });
    return results;
  }
};

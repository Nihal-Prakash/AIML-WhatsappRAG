#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <functional>
#include <queue>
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

  const float *data() const { return embeddings_.data(); }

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

  const float *get(std::size_t index) const {
    if (index >= size())
      throw std::out_of_range("vector index out of range\n");

    return embeddings_.data() + index * dim_;
  }

  std::vector<std::pair<std::size_t, float>>
  search(const std::vector<float> &query, std::size_t top_k) const {
    if (query.size() != dim_)
      throw std::invalid_argument("query dimentsion mismatch\n");

    if (top_k == 0 || size() == 0)
      return {};

    using Result = std::pair<float, std::size_t>;
    std::priority_queue<Result, std::vector<Result>, std::greater<Result>> top;

    for (std::size_t i = 0; i < size(); ++i) {
      const float *candidate = get(i);

      float score = 0.0f;
      for (std::size_t j = 0; j < dim_; ++j)
        score += query[j] * candidate[j];

      if (top.size() < top_k) {
        top.emplace(score, i);
      } else if (score > top.top().first) {
        top.pop();
        top.emplace(score, i);
      }
    }

    std::vector<std::pair<std::size_t, float>> results;
    while (!top.empty()) {
      results.emplace_back(top.top().second, top.top().first);
      top.pop();
    }

    std::reverse(results.begin(), results.end());
    return results;
  }
};

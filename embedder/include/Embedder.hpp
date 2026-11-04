#pragma once

#include "llama.h"
#include <string>
#include <vector>
#include <mutex>

class Embedder {
public:
  Embedder(const std::string &model_path, int threads = 8, int batch_tokens = 512);
  ~Embedder();

  Embedder(const Embedder &) = delete;
  Embedder &operator=(const Embedder &) = delete;

  std::vector<float> embed(const std::string &text);
  std::vector<std::vector<float>>
  embed_batch(const std::vector<std::string> &texts);
  std::size_t token_count(const std::string &text);
  int max_tokens() const;

private:
  std::string model_path_;

  llama_model *model_ = nullptr;
  llama_context *ctx_ = nullptr;
  llama_batch batch_{};
  int batch_tokens_;
  std::mutex mutex_;

  std::vector<llama_token> tokenize(const std::string &text);
};

/*
_   _ ___ _   _    _    _
| \ | |_ _| | | |  / \  | |
|  \| || || |_| | / _ \ | |
| |\  || ||  _  |/ ___ \| |___
|_| \_|___|_| |_/_/   \_\_____|

*/

#include "Embedder.hpp"
#include "llama.h"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <limits>

constexpr int BATCH_TOKENS = 2048;
constexpr int PARALLEL_SEQUENCES = 8;

namespace {
std::atomic<bool> verbose_logs{false};

void native_log(ggml_log_level level, const char *text, void *) {
  thread_local bool warning = false;
  if (level != GGML_LOG_LEVEL_CONT)
    warning = level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR;
  if (verbose_logs.load(std::memory_order_relaxed) || warning)
    std::fputs(text, stderr);
}
} // namespace

void set_embedder_verbose(bool enabled) {
  verbose_logs.store(enabled, std::memory_order_relaxed);
  llama_log_set(native_log, nullptr);
}

Embedder::Embedder(const std::string &model_path, int threads, int batch_tokens)
    : model_path_(model_path), batch_tokens_(batch_tokens) {
  if (threads < 1 || batch_tokens < 256 || batch_tokens > BATCH_TOKENS)
    throw std::invalid_argument("threads must be positive; batch_tokens must be 256..2048");
  set_embedder_verbose(verbose_logs.load(std::memory_order_relaxed));
  ggml_backend_load_all();
  llama_model_params model_params = llama_model_default_params();

  model_ = llama_model_load_from_file(model_path_.c_str(), model_params);

  if (!model_)
    throw std::runtime_error("failed to load model\n");

  llama_context_params ctx_params = llama_context_default_params();

  ctx_params.embeddings = true;
  ctx_params.n_ctx = BATCH_TOKENS;
  ctx_params.n_batch = batch_tokens_;
  ctx_params.n_ubatch = batch_tokens_;
  ctx_params.n_seq_max = PARALLEL_SEQUENCES;
  ctx_params.n_threads = threads;
  ctx_params.n_threads_batch = threads;
  ctx_ = llama_init_from_model(model_, ctx_params);

  if (!ctx_) {
    llama_model_free(model_);
    throw std::runtime_error("failed to create context");
  }
  batch_ = llama_batch_init(batch_tokens_, 0, 1);
}

Embedder::~Embedder() {
  llama_batch_free(batch_);
  if (ctx_)
    llama_free(ctx_);
  if (model_)
    llama_model_free(model_);
}

std::vector<llama_token> Embedder::tokenize(const std::string &text) {
  const llama_vocab *vocab = llama_model_get_vocab(model_);
  if (text.size() > std::numeric_limits<int32_t>::max())
    throw std::invalid_argument("text too large");
  std::vector<llama_token> tokens(max_tokens() + 1);
  int result = llama_tokenize(vocab, text.c_str(), text.size(), tokens.data(),
                              tokens.size(), true, true);
  if (result < 0) {
    throw std::invalid_argument("text exceeds native embedding token limit");
  }
  tokens.resize(result);
  return tokens;
}

std::size_t Embedder::token_count(const std::string &text) {
  if (text.size() > std::numeric_limits<int32_t>::max())
    throw std::invalid_argument("text too large");
  const int count = llama_tokenize(llama_model_get_vocab(model_), text.data(),
                                  text.size(), nullptr, 0, true, true);
  return count < 0 ? -int64_t(count) : count;
}

int Embedder::max_tokens() const {
  return std::min({int(llama_n_ctx_seq(ctx_)), llama_model_n_ctx_train(model_), BATCH_TOKENS});
}

std::vector<float> Embedder::embed(const std::string &text) {
  return embed_batch({text}).front();
}

std::vector<std::vector<float>>
Embedder::embed_batch(const std::vector<std::string> &texts) {
  if (texts.empty())
    return {};
  std::lock_guard<std::mutex> lock(mutex_);

  std::vector<std::vector<llama_token>> inputs;
  inputs.reserve(texts.size());

  for (const auto &text : texts) {
    if (text.empty())
      throw std::invalid_argument("text cannot be empty\n");

    inputs.push_back(tokenize(text));

    if (inputs.back().size() > static_cast<size_t>(max_tokens()))
      throw std::invalid_argument("text exceeds native embedding token limit");
  }

  const int n_embd = llama_model_n_embd_out(model_);
  std::vector<std::vector<float>> embeddings(texts.size(),
                                             std::vector<float>(n_embd, 0.0f));
  llama_batch &batch = batch_;
  batch.n_tokens = 0;
  size_t output_index = 0;
  int sequences = 0;

  auto process_batch = [&]() {
    if (batch.n_tokens == 0)
      return;

    llama_memory_clear(llama_get_memory(ctx_), true);

    if (llama_encode(ctx_, batch) != 0)
      throw std::runtime_error("model inference failed");

    int token_offset = 0;
    for (int seq_id = 0; seq_id < sequences; ++seq_id) {
      auto &embedding = embeddings[output_index + seq_id];
      const auto token_size = inputs[output_index + seq_id].size();
      if (llama_pooling_type(ctx_) != LLAMA_POOLING_TYPE_NONE) {
        const float *data = llama_get_embeddings_seq(ctx_, seq_id);
        if (!data)
          throw std::runtime_error("failed to get embedding");
        std::copy(data, data + n_embd, embedding.begin());
      } else {
        for (size_t i = 0; i < token_size; ++i) {
          const float *data = llama_get_embeddings_ith(ctx_, token_offset + i);
          if (!data)
            throw std::runtime_error("failed to get token embedding");
          for (int j = 0; j < n_embd; ++j)
            embedding[j] += data[j];
        }
        for (float &x : embedding)
          x /= token_size;
      }
      token_offset += token_size;

      float norm = 0.0f;

      for (float x : embeddings[output_index + seq_id]) {
        norm += x * x;
      }

      norm = std::sqrt(norm);
      if (!std::isfinite(norm) || norm <= 0.0f)
        throw std::runtime_error("invalid embedding norm");
      for (float &x : embedding)
        x /= norm;
    }

    output_index += sequences;
    sequences = 0;
    batch.n_tokens = 0;
  };

  for (const auto &tokens : inputs) {
    if (batch.n_tokens + tokens.size() > static_cast<size_t>(batch_tokens_) ||
        sequences == PARALLEL_SEQUENCES)
      process_batch();

    for (size_t i = 0; i < tokens.size(); ++i) {
      const int token_index = batch.n_tokens;
      batch.token[token_index] = tokens[i];
      batch.pos[token_index] = i;
      batch.n_seq_id[token_index] = 1;
      batch.seq_id[token_index][0] = sequences;
      batch.logits[token_index] = true;
      batch.n_tokens++;
    }

    sequences++;
  }

  process_batch();
  return embeddings;
}

#pragma once
#include "llama.h"
#include <array>
#include <string>
#include <vector>

std::array<uint8_t, 32> domain(const char *path, const char *scope, const std::string &boundary);
std::vector<uint32_t> tokenize(const llama_vocab *, const std::string &prompt, int limit);
std::string text(const llama_vocab *, const std::vector<llama_token> &);
void process(llama_context *, llama_batch_ext *, const uint32_t *, int start, int count, bool logits);
void decode_session(const char *path, ggml_backend_dev_t gpu = nullptr);

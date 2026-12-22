// Shared conservative prompt chunk policy. Explicit requests always win; callers
// still enforce expert slot limits. Long contexts reserve space for KV and scratch.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string_view>
namespace suc {
inline std::size_t prefill_chunk(std::string_view family, std::size_t tokens,
                                std::size_t requested = 0, bool exact = false,
                                bool batched = true, bool streamed = false) {
  if (!batched) return 1;
  if (requested) return requested;
  if (exact) return std::min<std::size_t>(streamed ? 64 : 16, std::max<std::size_t>(tokens, 1));
  std::size_t cap = 64;
  if (!streamed) {
    // Larger Qwen chunks failed paired hard-suite non-regression (98 vs 100/120).
    // They remain available through an explicit request, not automatic policy.
    if (family == "deepseek_v4" || family == "glm5_next") cap = tokens > 8192 ? 1024 : 4096;
  }
  return std::min(cap, std::max<std::size_t>(tokens, 1));
}

// Service profiles predate the CLI's large-chunk policy. Preserve their
// arithmetic boundaries unless a caller explicitly requests another chunk.
inline std::size_t service_prefill_chunk(std::string_view family, std::size_t context,
                                        std::size_t requested = 0, bool exact = false,
                                        bool batched = true, bool streamed = false) {
  if (!batched || exact)
    return prefill_chunk(family, context, requested, exact, batched, streamed);
  if (requested) return requested;
  return family == "glm5_next" ? 512 : 64;
}

// Per-file prompt chunks qualified on the paired hard suite (docs/optimization/QWEN4_CHUNK_QUALIFICATION.md, gate
// predeclared in QWEN4_CHUNK_QUALIFICATION_GATE.md). The chunk changes outputs, so it is recorded per qualified file,
// never chosen from timings. Key: the SHA-256 stored in the SUC1 footer (read at open, no hashing) and the file size.
// Service profiles only (suc1-server, SUCStudio engine); an explicit chunk always wins; unlisted files keep the
// family's service default. A failed qualification is listed with the default chunk to record the decision.
struct QualifiedChunk {
  std::string_view footer_sha256;
  uint64_t file_size;
  std::size_t chunk;
};
inline constexpr QualifiedChunk kQualifiedChunks[] = {
  // Qwen4-35B-A3B trained tcq22_e8 (l6t_qwen4_tcq22e8_trained.suc1): chunk 1024 passed, 98 vs 93 / 120
  {"c8d02faebcdffe4275b7b3bc5cc5494487c74068c4e4c249e889fef5cadb198b", 22240939008ull, 1024},
  // Qwen4-35B-A3B side8 (compress_qwen4_35b_a3b_side8): chunk 1024 failed, 103 vs 105 / 120 -> 64
  {"d1911cc67b3517afa90a1e042a6ba3e153b690715cdabb3fcd70ac3bfa2c1cc3", 31491241664ull, 64},
  // docs/optimization/CHUNK_QUALIFICATION_ALL_MODELS.md (gate: CHUNK_QUALIFICATION_ALL_MODELS_GATE.md)
  // Qwen3-8B (compress_qwen3_8b_final): chunk 1024 passed, 92 vs 92 / 120, no discordant case
  {"50e844d0fabca6d3cb8ee36927354cb8e305f18b82ab5e4ba9b2c8a93ffe5ae2", 4322202816ull, 1024},
  // Qwen3-30B-A3B (compress_qwen3_30b_a3b_final): chunk 1024 passed, 87 vs 87 / 120, no discordant case
  {"6781249bec42897309176e9c80f662ecac6369d9139e3f9c300f3a8deb9fbe61", 15931959808ull, 1024},
  // Qwen3.8-27B side8 (compress_qwen3.8_27b_side8): chunk 1024 passed, 89 vs 89 / 120, no discordant case
  {"b98f8e0d67dd6d61670a94cf75f1101d3b0b665b7ce7a361c3508b6fcb492f94", 16356997824ull, 1024},
  // Qwen3.8-Flash-Next side8 (compress_qwen3.8_flash_next_side8): chunk 1024 failed in October, 98 vs 100 / 120
  // (20261019T030052Z_eval_efficiency_q38_chunks, docs/optimization/QWEN_CHUNK_QUALIFICATION.md) -> 64
  {"0e783375bc950ae42f4a9df413f86ca01347d0544c8a05184db61d9dd2212b70", 96317565824ull, 64},
  // DeepSeek-V4-Flash tcq (compress_deepseek_v4_flash_tcq): chunk 1024 passed vs 64, 104 vs 101 / 120 (5 wins, 2 losses)
  {"67c0f61b81851647774ac5f5b32a96830ed618575be302fe690b2ebc48f1eb40", 96824710272ull, 1024},
  // GLM-5.3-Flash tcq (compress_glm5.3_flash_tcq): chunk 1024 passed vs 512, 101 vs 100 / 120 (1 win, 0 losses)
  {"c0dcad5808c51944cd7b59e3f4506c6a4f45593fe81d36efff7d6922edfd6a3d", 98999031424ull, 1024},
  // DeepSeek-V4-Flash tcq scales rw (L2 tcq-scales-ds4-glm, final): chunk 1024 passed vs 64, 104 vs 103 / 120 (3 / 2)
  {"8d3dd2360d52646a288d16c242b5853b8cd678cb105953ed170f141444927832", 96824710464ull, 1024},
  // GLM-5.3-Flash tcq scales rw (L2 tcq-scales-ds4-glm, final): chunk 1024 passed vs 512, 97 vs 96 / 120 (1 / 0)
  {"934d173a6149d333ac65dbba160e80c2b5623263e59fb7b5980b51fc52e173d6", 98999031680ull, 1024},
};
inline std::size_t qualified_chunk(std::string_view footer_sha256, uint64_t file_size) {
  for (const auto& q : kQualifiedChunks)
    if (q.footer_sha256 == footer_sha256 && q.file_size == file_size) return q.chunk;
  return 0;
}
// service_prefill_chunk with the file's qualified chunk, when one is recorded, in place of the family default
// (batched, non-exact prefill without an explicit chunk only).
inline std::size_t service_prefill_chunk_for_file(std::string_view family, std::size_t context,
                                                 std::string_view footer_sha256, uint64_t file_size,
                                                 std::size_t requested = 0, bool exact = false,
                                                 bool batched = true, bool streamed = false) {
  if (batched && !exact && !requested)
    if (const std::size_t q = qualified_chunk(footer_sha256, file_size)) return q;
  return service_prefill_chunk(family, context, requested, exact, batched, streamed);
}
}

// Hitting-set combinations for the word oracle.
#pragma once

#include "common.hpp"
#include "word_oracle.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace sc {

struct HitsetMotif {
    std::string id;
    int added_vertices = 0;
    std::vector<std::string> conflict_keys;
    std::vector<u64> coverage_mask; // W64 words (padded to multiple of 4 for AVX2)
    int coverage_count = 0;
    // An attachment can supply coverage when a word bank is available.
    bool has_coverage_mask = false;
    CandidateAttachment attach;
};

struct HitsetProblem {
    int n_words = 0;
    int w64 = 0;
    int w64_pad = 0; // multiple of 4 for AVX2
    std::vector<HitsetMotif> motifs;
};

struct HitsetCombo {
    std::vector<std::string> motif_ids;
    int comb_size = 0;
    int covered_count = 0;
    int n_words = 0;
    bool full_cover = false;
    int added_vertices = 0;
};

struct HitsetResult {
    std::string backend;
    int n_words = 0;
    int n_motifs_in = 0;
    int n_motifs_active = 0;
    int max_comb = 4;
    int top_k = 32;
    int full_cover_count = 0;
    long long elapsed_ms = 0;
    std::vector<HitsetCombo> hits;
};

// Parse pool.json into HitsetProblem (supports kill_words_hex, kill_words_u64, kill_indices,
// and optional ports/vertices + internal_edges when evaluated against a WordBank).
bool load_hitset_pool_json(const std::string &path, const WordBank *bank, const OracleOptions &oopt, HitsetProblem &out,
                           std::string &err);

// Run exact compatible 1..max_comb hitting-set search with AVX2 / 64-bit bitplane OR + popcount.
HitsetResult solve_hitset(const HitsetProblem &prob, int max_comb, int top_k, bool force_scalar = false);

// Format strict zero-float integer JSON result.
void format_hitset_result_json(const HitsetResult &res, std::string &out);

} // namespace sc

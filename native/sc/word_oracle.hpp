// AVX2 / Scalar bit-parallel Incompatible-Body-Word Oracle.
#pragma once

#include "common.hpp"
#include "graph.hpp"

#include <string>
#include <utility>
#include <vector>

namespace sc {

struct WordBank {
    int n_base = 0;
    int k = 0;
    int M = 0; // number of words
    int W = 0; // padded 64-bit words (multiple of 4 for AVX2)
    bool has_holes = false;
    // col_planes[(u * k + c) * W + p]: bit j is 1 iff word (64*p+j) colours u with c
    std::vector<u64> col_planes;
    // hole_planes[u * W + p]: bit j is 1 iff word (64*p+j) has a hole '.' at u (allocated iff has_holes)
    std::vector<u64> hole_planes;
    std::vector<u64> full_word_mask; // W words: 1 iff word has NO holes
    std::vector<u64> all_words_mask; // W words: 1 for 0..M-1
};

struct CandidateAttachment {
    std::string id;
    std::vector<int> remove;                         // X subset of B (optional)
    std::vector<std::vector<int>> vertices;          // Y: neighbours in B per new vertex
    std::vector<std::pair<int, int>> internal_edges; // edges among 0..r-1
};

struct OracleResult {
    std::string id;
    int status = 0; // 0 = BLOCKED, 1 = EXTENDS, 2 = INCONCLUSIVE
    bool blocked = true;
    bool all_blocked = false;
    double blocked_pct = 0.0;
    int total_words = 0;
    int eligible_words = 0;
    int checked_words = 0;
    int blocked_words = 0;
    int valid_words = 0;
    int inconclusive_words = 0;
    int first_word = -1;
    std::vector<int> extension;
    u64 nodes = 0;
    bool short_circuited = false;
    std::vector<u64> blocked_mask; // populated when opt.record_blocked_mask is true (eligible & ~valid)
};

struct OracleOptions {
    bool short_circuit = true;
    u64 node_limit = 16384;
    bool force_scalar = false;
    bool record_blocked_mask = false;
};

bool load_word_bank(const std::string &path, int n_base_hint, int k_hint, const Graph *base_graph,
                    const std::string &base_name, WordBank &bank, std::string &err);
bool validate_bank_edges(const Graph &g, const WordBank &bank, std::string &err);

bool parse_candidate_jsonl(const char *line, size_t len, CandidateAttachment &cand, std::string &err);
void format_oracle_result_json(const OracleResult &r, const char *backend_name, std::string &out);

OracleResult eval_word_oracle(const WordBank &bank, const CandidateAttachment &cand, const OracleOptions &opt);

} // namespace sc

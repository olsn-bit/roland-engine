#include "speculative.h"
#include "speculative-solospec.h"
#include "llama.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#define CHECK(cond, msg) do { if (!(cond)) { std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg); std::exit(1); } } while (0)

static void test_litetree_parity() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> jitter(-0.02f, 0.02f);

    const int32_t rows = 31;
    const int32_t k = 20;
    const int32_t nslot = k + 1;

    std::vector<llama_token> target_seq(40);
    for (int32_t i = 0; i < 40; ++i) {
        target_seq[i] = 100 + ((i * 7 + 3) % 50);
    }

    std::vector<llama_token> ids((size_t) rows * k);
    std::vector<float> scores((size_t) rows * nslot * k);

    for (int32_t r = 0; r < rows; ++r) {
        const llama_token true_tok = target_seq[r + 1];
        ids[(size_t) r * k + 0] = true_tok;
        for (int32_t c = 1; c < k; ++c) {
            ids[(size_t) r * k + c] = 200 + r * 30 + (c - 1);
        }
        if (r == 3 || r == 7) {
            std::swap(ids[(size_t) r * k + 0], ids[(size_t) r * k + 1]);
        }
        for (int32_t s = 0; s < nslot; ++s) {
            const size_t base = ((size_t) r * nslot + s) * k;
            for (int32_t c = 0; c < k; ++c) {
                const llama_token tok = ids[(size_t) r * k + c];
                if (tok == true_tok) {
                    scores[base + c] = (r == 3 || r == 7) ? -0.18f : -0.05f;
                } else if (c == 0) {
                    scores[base + c] = -0.14f;
                } else {
                    scores[base + c] = -3.5f - 0.1f * c + jitter(rng);
                }
            }
        }
    }

    const solospec_tree tree = solospec_litetree_build(scores.data(), ids.data(), rows, k, target_seq[0], 32);
    CHECK(tree.tokens.size() == 32, "tree size != 32");
    CHECK(tree.parents[0] == -1, "root parent != -1");
    CHECK(tree.depths[0] == 0, "root depth != 0");

    const std::vector<uint8_t> mask = solospec_build_tree_causal_mask(tree.parents);
    CHECK(mask[0] == 1, "root mask != 1");
    for (size_t j = 1; j < 32; ++j) {
        CHECK(mask[j] == 0, "root sees non-root");
        CHECK(mask[j * 32 + 0] == 1, "node misses root");
        CHECK(mask[j * 32 + (size_t) tree.parents[j]] == 1, "node misses parent");
    }

    std::vector<llama_token> target_next(tree.tokens.size(), 999);
    for (size_t node = 0; node < tree.tokens.size(); ++node) {
        std::vector<llama_token> path;
        int32_t cur = (int32_t) node;
        while (cur != -1) {
            path.push_back(tree.tokens[(size_t) cur]);
            cur = tree.parents[(size_t) cur];
        }
        std::reverse(path.begin(), path.end());
        bool match = true;
        for (size_t i = 0; i < path.size(); ++i) {
            if (path[i] != target_seq[i]) {
                match = false;
                break;
            }
        }
        if (match && path.size() < target_seq.size()) {
            target_next[node] = target_seq[path.size()];
        }
    }

    const solospec_walk_result walk = solospec_walk_accepted_tree(tree.tokens, tree.parents, target_next);
    std::vector<llama_token> committed;
    for (int32_t idx : walk.accepted_nodes) {
        committed.push_back(tree.tokens[(size_t) idx]);
    }
    committed.push_back(walk.bonus);
    CHECK(committed.size() >= 10, "litetree committed too few");
    for (size_t i = 0; i < committed.size(); ++i) {
        CHECK(committed[i] == target_seq[i], "litetree AR mismatch");
    }

    std::printf("[PASS] test_litetree_parity: committed=%zu (vs 3 chain-only), 100%% AR-exact\n", committed.size());
}

static void test_soft_carry_parity() {
    const float logits[10] = { 0.1f, 2.5f, -1.0f, 99.0f, 1.2f, 0.4f, -0.5f, 0.2f, 0.0f, -2.0f };
    const auto carried = solospec_soft_carry(logits, 10, /*mask_id=*/3, /*topk=*/8);
    CHECK(carried.size() == 8, "soft carry size != 8");
    double sum = 0.0;
    for (size_t i = 0; i < carried.size(); ++i) {
        CHECK(carried[i].first != 3, "soft carry leaked mask_id");
        if (i > 0) {
            CHECK(carried[i - 1].second >= carried[i].second, "soft carry not sorted");
        }
        sum += carried[i].second;
    }
    CHECK(std::fabs(sum - 1.0) < 1e-5, "soft carry sum != 1");
    CHECK(carried[0].first == 1, "soft carry top1 != 1");
    std::printf("[PASS] test_soft_carry_parity: top1=%d, sum=%.6f\n", (int) carried[0].first, sum);
}

static llama_token argmax_logits(const float * logits, int32_t n_vocab) {
    llama_token best = 0;
    float best_v = logits[0];
    for (int32_t i = 1; i < n_vocab; ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = (llama_token) i;
        }
    }
    return best;
}

static void test_live_gguf_ar_equivalence(const std::string & model_path, int32_t n_gen, const std::string & lora_path = "", int32_t ngl = 0, int32_t spec_width = 0) {
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    CHECK(model != nullptr, "failed to load GGUF model");

    llama_adapter_lora * lora = nullptr;
    if (!lora_path.empty()) {
        lora = llama_adapter_lora_init(model, lora_path.c_str());
        CHECK(lora != nullptr, "failed to load SoloSpec GGUF LoRA");
        std::printf("[INFO] Loaded SoloSpec LoRA: %s\n", lora_path.c_str());
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    const std::string prompt = "def fib(n):\n    if n <= 1:\n        return n\n";
    std::vector<llama_token> prompt_toks(128);
    int32_t n_prompt = llama_tokenize(vocab, prompt.c_str(), (int32_t) prompt.size(),
            prompt_toks.data(), (int32_t) prompt_toks.size(), true, false);
    CHECK(n_prompt > 0, "tokenize failed");
    prompt_toks.resize((size_t) n_prompt);

    // Pick a valid mask token (fim_pad, pad, or eos)
    llama_token mask_id = llama_vocab_fim_pad(vocab);
    if (mask_id == LLAMA_TOKEN_NULL) {
        mask_id = llama_vocab_pad(vocab);
    }
    if (mask_id == LLAMA_TOKEN_NULL) {
        mask_id = llama_vocab_eos(vocab);
    }

    auto make_ctx = [&]() {
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx       = 512;
        cparams.n_batch     = 128;
        cparams.n_ubatch    = 128;
        cparams.n_seq_max   = 2; // seq 0 = verified trunk, seq 1 = scratch draft
        cparams.n_threads   = 8;
        cparams.n_threads_batch = 8;
        llama_context * ctx = llama_init_from_model(model, cparams);
        CHECK(ctx != nullptr, "llama_init_from_model failed");
        return ctx;
    };

    // 1. Standard Autoregressive (AR) reference
    std::vector<llama_token> ar_out;
    double ar_ms = 0.0;
    {
        llama_context * ctx = make_ctx();
        llama_batch b = llama_batch_init(128, 0, 1);
        b.n_tokens = n_prompt;
        for (int32_t i = 0; i < n_prompt; ++i) {
            b.token[i]     = prompt_toks[(size_t) i];
            b.pos[i]       = i;
            b.n_seq_id[i]  = 1;
            b.seq_id[i][0] = 0;
            b.logits[i]    = (i == n_prompt - 1) ? 1 : 0;
        }
        int rc = llama_decode(ctx, b);
        CHECK(rc == 0, "AR prefill decode failed");
        const float * lg = llama_get_logits_ith(ctx, -1);
        CHECK(lg != nullptr, "AR prefill logits null");
        llama_token cur = argmax_logits(lg, n_vocab);
        ar_out.push_back(cur);

        const auto t0 = std::chrono::steady_clock::now();
        for (int32_t step = 1; step < n_gen; ++step) {
            b.n_tokens     = 1;
            b.token[0]     = cur;
            b.pos[0]       = n_prompt + step - 1;
            b.n_seq_id[0]  = 1;
            b.seq_id[0][0] = 0;
            b.logits[0]    = 1;
            rc = llama_decode(ctx, b);
            CHECK(rc == 0, "AR step decode failed");
            lg = llama_get_logits_ith(ctx, -1);
            CHECK(lg != nullptr, "AR step logits null");
            cur = argmax_logits(lg, n_vocab);
            ar_out.push_back(cur);
        }
        ar_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        llama_batch_free(b);
        llama_free(ctx);
    }

    // 2. Two-Pass SoloSpec (Pass 1 bidirectional draft on scratch seq 1 -> rollback -> Pass 2 causal verify on seq 0)
    std::vector<llama_token> spec_out;
    int32_t rounds = 0;
    int32_t total_accepted = 0;
    double spec_ms = 0.0;
    {
        llama_context * ctx = make_ctx();
        llama_memory_t mem = llama_get_memory(ctx);
        llama_batch b = llama_batch_init(128, 0, 1);
        b.n_tokens = n_prompt;
        for (int32_t i = 0; i < n_prompt; ++i) {
            b.token[i]     = prompt_toks[(size_t) i];
            b.pos[i]       = i;
            b.n_seq_id[i]  = 1;
            b.seq_id[i][0] = 0;
            b.logits[i]    = (i == n_prompt - 1) ? 1 : 0;
        }
        int rc = llama_decode(ctx, b);
        CHECK(rc == 0, "SoloSpec prefill decode failed");
        const float * lg = llama_get_logits_ith(ctx, -1);
        CHECK(lg != nullptr, "SoloSpec prefill logits null");
        llama_token pending = argmax_logits(lg, n_vocab);
        spec_out.push_back(pending);

        llama_pos pos = n_prompt;
        const int32_t width = spec_width > 1 ? spec_width : (lora ? 16 : 6);
        const auto t0 = std::chrono::steady_clock::now();
        while ((int32_t) spec_out.size() < n_gen) {
            rounds++;
            std::vector<llama_token> proposal;
            bool ok = solospec_draft_block(
                    ctx, lora, 1.0f, /*seq_id=*/0, /*scratch_seq=*/1,
                    pos, pending, mask_id, width, proposal);
            CHECK(ok && (int32_t) proposal.size() == width - 1, "solospec_draft_block failed");

            // Snapshot seq 0 -> seq 1 before Pass 2 so hybrid recurrent/GDN models can cleanly
            // restore if any draft token is rejected (pure KV models rewind seq 0 in O(1)).
            llama_memory_seq_rm(mem, 1, -1, -1);
            llama_memory_seq_cp(mem, 0, 1, -1, -1);

            // Pass 2: Causal verification of [pending, proposal...] on seq 0
            b.n_tokens = width;
            for (int32_t i = 0; i < width; ++i) {
                b.token[i]     = (i == 0) ? pending : proposal[(size_t) (i - 1)];
                b.pos[i]       = pos + i;
                b.n_seq_id[i]  = 1;
                b.seq_id[i][0] = 0;
                b.logits[i]    = 1;
            }
            rc = llama_decode(ctx, b);
            CHECK(rc == 0, "Pass 2 verify decode failed");

            int32_t accepted = 0;
            llama_token bonus = LLAMA_TOKEN_NULL;
            for (int32_t i = 0; i < width - 1; ++i) {
                const float * vlg = llama_get_logits_ith(ctx, i);
                CHECK(vlg != nullptr, "Pass 2 verify logits null");
                llama_token pred = argmax_logits(vlg, n_vocab);
                if (pred == proposal[(size_t) i]) {
                    accepted++;
                } else {
                    bonus = pred;
                    break;
                }
            }
            if (bonus == LLAMA_TOKEN_NULL) {
                const float * vlg = llama_get_logits_ith(ctx, width - 1);
                CHECK(vlg != nullptr, "Pass 2 bonus logits null");
                bonus = argmax_logits(vlg, n_vocab);
            }

            // Roll back rejected tail on seq 0: O(1) on pure KV; snapshot+commit on hybrid GDN/Mamba.
            const llama_pos keep_end = pos + 1 + accepted;
            if (accepted < width - 1) {
                if (!llama_memory_seq_rm(mem, 0, keep_end, -1)) {
                    llama_memory_seq_rm(mem, 0, -1, -1);
                    llama_memory_seq_cp(mem, 1, 0, -1, -1);
                    b.n_tokens = 1 + accepted;
                    for (int32_t i = 0; i < 1 + accepted; ++i) {
                        b.token[i]     = (i == 0) ? pending : proposal[(size_t) (i - 1)];
                        b.pos[i]       = pos + i;
                        b.n_seq_id[i]  = 1;
                        b.seq_id[i][0] = 0;
                        b.logits[i]    = 0;
                    }
                    rc = llama_decode(ctx, b);
                    CHECK(rc == 0, "Hybrid GDN commit decode failed");
                }
            }
            llama_memory_seq_rm(mem, 1, -1, -1);

            for (int32_t i = 0; i < accepted && (int32_t) spec_out.size() < n_gen; ++i) {
                spec_out.push_back(proposal[(size_t) i]);
            }
            total_accepted += accepted;
            if ((int32_t) spec_out.size() < n_gen) {
                spec_out.push_back(bonus);
            }
            pending = bonus;
            pos = keep_end;
        }
        spec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        llama_batch_free(b);
        llama_free(ctx);
    }

    CHECK(ar_out.size() == spec_out.size(), "output length mismatch");
    for (size_t i = 0; i < ar_out.size(); ++i) {
        if (ar_out[i] != spec_out[i]) {
            std::fprintf(stderr, "[FAIL] mismatch at token %zu: AR=%d vs SoloSpec=%d\n",
                    i, (int) ar_out[i], (int) spec_out[i]);
            std::exit(1);
        }
    }
    const double mean_commit = rounds > 0 ? (double) (total_accepted + rounds) / rounds : 0.0;
    const double ar_tps   = ar_ms   > 0.0 ? (double) (n_gen - 1) / (ar_ms / 1000.0)   : 0.0;
    const double spec_tps = spec_ms > 0.0 ? (double) (n_gen - 1) / (spec_ms / 1000.0) : 0.0;
    const double speedup  = ar_tps  > 0.0 ? spec_tps / ar_tps : 0.0;
    std::printf("[PASS] test_live_gguf_ar_equivalence: %zu/%zu tokens 100%% BIT-EXACT | rounds=%d mean_commit=%.2f tok/round (accepted=%d) | AR=%.2f t/s (%.0fms) vs SoloSpec=%.2f t/s (%.0fms) => %.2fx\n",
            spec_out.size(), ar_out.size(), rounds, mean_commit, total_accepted, ar_tps, ar_ms, spec_tps, spec_ms, speedup);

    if (lora) {
        llama_adapter_lora_free(lora);
    }
    llama_model_free(model);
    llama_backend_free();
}

static void test_speculative_api_registration() {
    CHECK(common_speculative_type_from_name("draft-solospec") == COMMON_SPECULATIVE_TYPE_DRAFT_SOLOSPEC,
            "draft-solospec name lookup failed");
    CHECK(common_speculative_type_to_str(COMMON_SPECULATIVE_TYPE_DRAFT_SOLOSPEC) == "draft-solospec",
            "draft-solospec to_str failed");
    common_params_speculative sp;
    sp.types = { COMMON_SPECULATIVE_TYPE_DRAFT_SOLOSPEC };
    sp.draft.n_max = 16;
    CHECK(common_speculative_n_max(&sp) == 16, "draft-solospec n_max mismatch");
    CHECK(sp.need_n_rs_seq() == 16u, "draft-solospec must request recurrent-state sequences");
    std::printf("[PASS] test_speculative_api_registration: draft-solospec wired (n_max=16, rs_seq=16)\n");
}

int main(int argc, char ** argv) {
    test_speculative_api_registration();
    test_litetree_parity();
    test_soft_carry_parity();
    if (argc >= 2) {
        std::string lora_path = (argc >= 4 && std::string(argv[3]) != "-") ? argv[3] : "";
        int32_t ngl = argc >= 5 ? std::atoi(argv[4]) : 0;
        int32_t width = argc >= 6 ? std::atoi(argv[5]) : 0;
        test_live_gguf_ar_equivalence(argv[1], argc >= 3 ? std::atoi(argv[2]) : 16, lora_path, ngl, width);
    }
    return 0;
}

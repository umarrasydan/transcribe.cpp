// qwen3_asr_score_candidates_unit.cpp - unit + real-model parity tests for
// transcribe_score_candidates on Qwen3-ASR.

#include "transcribe.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#ifndef TRANSCRIBE_TEST_FIXTURES_DIR
#    error "TRANSCRIBE_TEST_FIXTURES_DIR must be defined by the build system"
#endif

namespace {

const std::string g_fixtures_dir = TRANSCRIBE_TEST_FIXTURES_DIR;
int               g_failures     = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                                                        \
    do {                                                                                                             \
        const double _a = static_cast<double>(a);                                                                    \
        const double _b = static_cast<double>(b);                                                                    \
        if (!std::isfinite(_a) || !std::isfinite(_b) || std::fabs(_a - _b) > (tol)) {                                \
            std::fprintf(stderr, "FAIL %s:%d: |%s (%.6f) - %s (%.6f)| > %.6f\n", __FILE__, __LINE__, #a, _a, #b, _b, \
                         static_cast<double>(tol));                                                                  \
            ++g_failures;                                                                                            \
        }                                                                                                            \
    } while (0)

void test_api_validation(struct transcribe_session * session) {
    std::vector<float> pcm(16000, 0.0f);
    const char *       cands[2] = { "hello", "world" };
    float              out[2]   = { 0.0f, 0.0f };

    struct transcribe_run_params rp;
    transcribe_run_params_init(&rp);
    rp.language = "en";

    CHECK(transcribe_score_candidates(nullptr, pcm.data(), 16000, &rp, cands, 2, out) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(transcribe_score_candidates(session, nullptr, 16000, &rp, cands, 2, out) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(transcribe_score_candidates(session, pcm.data(), 0, &rp, cands, 2, out) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(transcribe_score_candidates(session, pcm.data(), 16000, nullptr, cands, 2, out) ==
          TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(transcribe_score_candidates(session, pcm.data(), 16000, &rp, nullptr, 2, out) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(transcribe_score_candidates(session, pcm.data(), 16000, &rp, cands, 0, out) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(transcribe_score_candidates(session, pcm.data(), 16000, &rp, cands, 2, nullptr) ==
          TRANSCRIBE_ERR_INVALID_ARG);

    // NULL candidate string.
    const char * bad_cands[2] = { "hello", nullptr };
    CHECK(transcribe_score_candidates(session, pcm.data(), 16000, &rp, bad_cands, 2, out) ==
          TRANSCRIBE_ERR_INVALID_ARG);

    // Missing / empty language is rejected.
    struct transcribe_run_params no_lang = rp;
    no_lang.language                     = nullptr;
    CHECK(transcribe_score_candidates(session, pcm.data(), 16000, &no_lang, cands, 2, out) ==
          TRANSCRIBE_ERR_INVALID_ARG);
    no_lang.language = "";
    CHECK(transcribe_score_candidates(session, pcm.data(), 16000, &no_lang, cands, 2, out) ==
          TRANSCRIBE_ERR_INVALID_ARG);

    // Bad struct_size is rejected.
    struct transcribe_run_params bad_sz = rp;
    bad_sz.struct_size                  = 0;
    CHECK(transcribe_score_candidates(session, pcm.data(), 16000, &bad_sz, cands, 2, out) ==
          TRANSCRIBE_ERR_BAD_STRUCT_SIZE);

    // Non-finite PCM is rejected.
    std::vector<float> nan_pcm(1600, 0.0f);
    nan_pcm[10] = std::numeric_limits<float>::quiet_NaN();
    CHECK(transcribe_score_candidates(session, nan_pcm.data(), 1600, &rp, cands, 2, out) == TRANSCRIBE_ERR_INVALID_ARG);
}

void test_unsupported_arch() {
    const std::string            fixture = g_fixtures_dir + "/arch_cohere_minimal.gguf";
    transcribe_model_load_params mp;
    transcribe_model_load_params_init(&mp);
    mp.backend                  = TRANSCRIBE_BACKEND_CPU;
    struct transcribe_model * m = nullptr;
    if (transcribe_model_load_file(fixture.c_str(), &mp, &m) != TRANSCRIBE_OK || m == nullptr) {
        std::fprintf(stderr, "FAIL: could not load %s\n", fixture.c_str());
        ++g_failures;
        return;
    }
    transcribe_session_params sp;
    transcribe_session_params_init(&sp);
    struct transcribe_session * s = nullptr;
    CHECK(transcribe_session_init(m, &sp, &s) == TRANSCRIBE_OK);
    if (s != nullptr) {
        std::vector<float>           pcm(1600, 0.0f);
        const char *                 cands[2] = { "a", "b" };
        float                        out[2]   = { 0.0f, 0.0f };
        struct transcribe_run_params rp;
        transcribe_run_params_init(&rp);
        rp.language = "en";
        CHECK(transcribe_score_candidates(s, pcm.data(), 1600, &rp, cands, 2, out) == TRANSCRIBE_ERR_NOT_IMPLEMENTED);
        transcribe_session_free(s);
    }
    transcribe_model_free(m);
}

void test_invariants_on_session(struct transcribe_session * s, const char * cand_a, const char * cand_b) {
    // 1 second synthetic audio so mel + encoder + decoder all run.
    std::vector<float> pcm(16000, 0.0f);
    for (size_t i = 0; i < pcm.size(); ++i) {
        pcm[i] = 0.05f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 16000.0f);
    }

    struct transcribe_run_params rp;
    transcribe_run_params_init(&rp);
    rp.language = "en";

    // Score A alone, B alone, [A, B], and [B, A].
    float        lp_a_only  = 0.0f;
    float        lp_b_only  = 0.0f;
    float        lp_ab[2]   = { 0.0f, 0.0f };
    float        lp_ba[2]   = { 0.0f, 0.0f };
    const char * one_a[1]   = { cand_a };
    const char * one_b[1]   = { cand_b };
    const char * pair_ab[2] = { cand_a, cand_b };
    const char * pair_ba[2] = { cand_b, cand_a };

    CHECK(transcribe_score_candidates(s, pcm.data(), static_cast<int>(pcm.size()), &rp, one_a, 1, &lp_a_only) ==
          TRANSCRIBE_OK);
    CHECK(transcribe_score_candidates(s, pcm.data(), static_cast<int>(pcm.size()), &rp, one_b, 1, &lp_b_only) ==
          TRANSCRIBE_OK);
    CHECK(transcribe_score_candidates(s, pcm.data(), static_cast<int>(pcm.size()), &rp, pair_ab, 2, lp_ab) ==
          TRANSCRIBE_OK);
    CHECK(transcribe_score_candidates(s, pcm.data(), static_cast<int>(pcm.size()), &rp, pair_ba, 2, lp_ba) ==
          TRANSCRIBE_OK);

    CHECK(lp_a_only < 0.0f && lp_b_only < 0.0f);
    // Common-prefix sharing and KV rewind must match independent single-candidate scoring and be order-invariant.
    CHECK_NEAR(lp_ab[0], lp_a_only, 1e-3);
    CHECK_NEAR(lp_ab[1], lp_b_only, 1e-3);
    CHECK_NEAR(lp_ba[0], lp_b_only, 1e-3);
    CHECK_NEAR(lp_ba[1], lp_a_only, 1e-3);

    // Empty candidate returns 0.0 without touching the other candidate's score.
    const char * with_empty[2] = { "", cand_a };
    float        lp_empty[2]   = { -1.0f, 0.0f };
    CHECK(transcribe_score_candidates(s, pcm.data(), static_cast<int>(pcm.size()), &rp, with_empty, 2, lp_empty) ==
          TRANSCRIBE_OK);
    CHECK_NEAR(lp_empty[0], 0.0f, 1e-6);
    CHECK_NEAR(lp_empty[1], lp_a_only, 1e-3);

    // With no common prefix, the fifth poll can only happen inside the multi-token suffix.
    int polls = 0;
    transcribe_set_abort_callback(s, [](void * data) { return ++*static_cast<int *>(data) >= 5; }, &polls);
    CHECK(transcribe_score_candidates(s, pcm.data(), static_cast<int>(pcm.size()), &rp, with_empty, 2, lp_empty) ==
          TRANSCRIBE_ERR_ABORTED);
    transcribe_set_abort_callback(s, nullptr, nullptr);
    CHECK(!transcribe_was_aborted(s));

    // Prefix-of-another candidate ([prefix, prefix + suffix]).
    std::string  longer_str = std::string(cand_a) + " more";
    const char * nested[2]  = { cand_a, longer_str.c_str() };
    float        lp_nest[2] = { 0.0f, 0.0f };
    CHECK(transcribe_score_candidates(s, pcm.data(), static_cast<int>(pcm.size()), &rp, nested, 2, lp_nest) ==
          TRANSCRIBE_OK);
    CHECK_NEAR(lp_nest[0], lp_a_only, 1e-3);
    CHECK(lp_nest[1] < lp_nest[0]);
}

bool always_abort(void *) {
    return true;
}

// Independent oracle check: run greedy decode via transcribe_run, then verify
// teacher-forced score_candidates ranks the greedy transcript strictly above
// perturbations at start, middle, and end, and leaves the stored transcript
// and was_aborted state untouched.
void test_greedy_oracle_and_abort(struct transcribe_session * s, const std::vector<float> & pcm) {
    struct transcribe_run_params rp;
    transcribe_run_params_init(&rp);
    rp.language = "en";

    CHECK(transcribe_run(s, pcm.data(), static_cast<int>(pcm.size()), &rp) == TRANSCRIBE_OK);
    const std::string greedy = transcribe_full_text(s);
    CHECK(!greedy.empty());
    CHECK(!transcribe_was_aborted(s));

    // Perturb start, middle, and end so prefill, common prefix, and diverging suffix are all exercised.
    const std::string bad_start = "Zebra " + greedy;
    const std::string bad_end   = greedy + " banana";
    std::string       bad_mid   = greedy;
    if (const size_t sp = bad_mid.find(' '); sp != std::string::npos) {
        bad_mid.insert(sp + 1, "xylophone ");
    } else {
        bad_mid += " xylophone";
    }
    const char * cands[4] = { greedy.c_str(), bad_start.c_str(), bad_mid.c_str(), bad_end.c_str() };
    float        out[4]   = { 0.0f, 0.0f, 0.0f, 0.0f };
    CHECK(transcribe_score_candidates(s, pcm.data(), static_cast<int>(pcm.size()), &rp, cands, 4, out) ==
          TRANSCRIBE_OK);
    CHECK(out[0] > out[1]);
    CHECK(out[0] > out[2]);
    CHECK(out[0] > out[3]);

    // Stored transcript result must be untouched after scoring.
    CHECK(std::string(transcribe_full_text(s)) == greedy);
    CHECK(!transcribe_was_aborted(s));

    // Aborting score_candidates must return TRANSCRIBE_ERR_ABORTED without setting was_aborted on the stored result.
    transcribe_set_abort_callback(s, always_abort, nullptr);
    CHECK(transcribe_score_candidates(s, pcm.data(), static_cast<int>(pcm.size()), &rp, cands, 2, out) ==
          TRANSCRIBE_ERR_ABORTED);
    transcribe_set_abort_callback(s, nullptr, nullptr);
    CHECK(!transcribe_was_aborted(s));
    CHECK(std::string(transcribe_full_text(s)) == greedy);
}

// Minimal 16-bit PCM WAV reader for optional real-audio oracle test.
bool read_wav_pcm16_or_f32(const char * path, std::vector<float> & out) {
    FILE * f = std::fopen(path, "rb");
    if (f == nullptr) {
        return false;
    }
    unsigned char hdr[12];
    if (std::fread(hdr, 1, 12, f) != 12 || std::memcmp(hdr, "RIFF", 4) != 0 || std::memcmp(hdr + 8, "WAVE", 4) != 0) {
        std::fclose(f);
        return false;
    }
    uint16_t audio_fmt = 0;
    uint16_t bits      = 0;
    while (true) {
        unsigned char ch[8];
        if (std::fread(ch, 1, 8, f) != 8) {
            break;
        }
        const uint32_t sz = static_cast<uint32_t>(ch[4]) | (static_cast<uint32_t>(ch[5]) << 8) |
                            (static_cast<uint32_t>(ch[6]) << 16) | (static_cast<uint32_t>(ch[7]) << 24);
        if (std::memcmp(ch, "fmt ", 4) == 0 && sz >= 16) {
            std::vector<unsigned char> fmt(sz);
            if (std::fread(fmt.data(), 1, sz, f) != sz) {
                break;
            }
            audio_fmt = static_cast<uint16_t>(fmt[0] | (fmt[1] << 8));
            bits      = static_cast<uint16_t>(fmt[14] | (fmt[15] << 8));
        } else if (std::memcmp(ch, "data", 4) == 0) {
            if (audio_fmt == 1 && bits == 16) {
                std::vector<int16_t> raw(sz / 2);
                if (std::fread(raw.data(), 2, raw.size(), f) == raw.size()) {
                    out.resize(raw.size());
                    for (size_t i = 0; i < raw.size(); ++i) {
                        out[i] = static_cast<float>(raw[i]) / 32768.0f;
                    }
                    std::fclose(f);
                    return true;
                }
            } else if (audio_fmt == 3 && bits == 32) {
                out.resize(sz / 4);
                if (std::fread(out.data(), 4, out.size(), f) == out.size()) {
                    std::fclose(f);
                    return true;
                }
            }
            break;
        } else {
            if (std::fseek(f, static_cast<long>(sz + (sz & 1u)), SEEK_CUR) != 0) {
                break;
            }
        }
    }
    std::fclose(f);
    return false;
}

}  // namespace

int main() {
    test_unsupported_arch();

    // Minimal fixture: tests API validation, common-prefix sharing, KV rewind, and empty/nested candidates on CPU.
    {
        const std::string            fixture = g_fixtures_dir + "/arch_qwen3_asr_minimal.gguf";
        transcribe_model_load_params mp;
        transcribe_model_load_params_init(&mp);
        mp.backend                  = TRANSCRIBE_BACKEND_CPU;
        struct transcribe_model * m = nullptr;
        CHECK(transcribe_model_load_file(fixture.c_str(), &mp, &m) == TRANSCRIBE_OK);
        if (m != nullptr) {
            transcribe_session_params sp;
            transcribe_session_params_init(&sp);
            struct transcribe_session * s = nullptr;
            CHECK(transcribe_session_init(m, &sp, &s) == TRANSCRIBE_OK);
            if (s != nullptr) {
                test_api_validation(s);
                // Minimal fixture has no BPE merge table, so candidate scoring rejects cleanly with TRANSCRIBE_ERR_GGUF.
                std::vector<float>           pcm(1600, 0.0f);
                const char *                 cands[2] = { "system", "user" };
                float                        out[2]   = { 0.0f, 0.0f };
                struct transcribe_run_params rp;
                transcribe_run_params_init(&rp);
                rp.language = "en";
                CHECK(transcribe_score_candidates(s, pcm.data(), 1600, &rp, cands, 2, out) == TRANSCRIBE_ERR_GGUF);
                transcribe_session_free(s);
            }
            transcribe_model_free(m);
        }
    }

    // Optional real-model check on both AUTO (Metal) and CPU when TRANSCRIBE_TEST_QWEN3_ASR_MODEL is set.
    if (const char * model_path = std::getenv("TRANSCRIBE_TEST_QWEN3_ASR_MODEL");
        model_path != nullptr && model_path[0] != '\0') {
        std::vector<float> real_pcm;
        if (const char * wav_path = std::getenv("TRANSCRIBE_TEST_AUDIO_WAV");
            wav_path != nullptr && wav_path[0] != '\0') {
            CHECK(read_wav_pcm16_or_f32(wav_path, real_pcm));
            // Cap at 5 seconds so CPU oracle check stays fast.
            if (real_pcm.size() > 5 * 16000) {
                real_pcm.resize(5 * 16000);
            }
        }
        const transcribe_backend_request backends[2] = { TRANSCRIBE_BACKEND_AUTO, TRANSCRIBE_BACKEND_CPU };
        for (transcribe_backend_request backend : backends) {
            transcribe_model_load_params mp;
            transcribe_model_load_params_init(&mp);
            mp.backend                  = backend;
            struct transcribe_model * m = nullptr;
            CHECK(transcribe_model_load_file(model_path, &mp, &m) == TRANSCRIBE_OK);
            if (m != nullptr) {
                transcribe_session_params sp;
                transcribe_session_params_init(&sp);
                struct transcribe_session * s = nullptr;
                CHECK(transcribe_session_init(m, &sp, &s) == TRANSCRIBE_OK);
                if (s != nullptr) {
                    test_invariants_on_session(s, "We opened Meannit right before the meeting.",
                                               "We opened minute right before the meeting.");
                    if (!real_pcm.empty()) {
                        test_greedy_oracle_and_abort(s, real_pcm);
                    }
                    transcribe_session_free(s);
                }
                transcribe_model_free(m);
            }
        }
    }

    if (g_failures > 0) {
        std::fprintf(stderr, "qwen3_asr_score_candidates_unit: %d failures\n", g_failures);
        return EXIT_FAILURE;
    }
    std::fprintf(stdout, "qwen3_asr_score_candidates_unit: ok\n");
    return EXIT_SUCCESS;
}

#include "autotune.h"

#include "common.h"
#include "fit.h"
#include "gguf.h"
#include "log.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <deque>
#include <limits>
#include <map>

static const size_t MiB = 1024 * 1024;

//
// model facts from the GGUF metadata and tensor table
//

static bool autotune_gguf_type_u32(const struct gguf_context * ctx, const std::string & key, uint32_t & out) {
    const int64_t id = gguf_find_key(ctx, key.c_str());
    if (id < 0) {
        return false;
    }
    switch (gguf_get_kv_type(ctx, id)) {
        case GGUF_TYPE_UINT8:  out = gguf_get_val_u8 (ctx, id); return true;
        case GGUF_TYPE_INT8:   out = (uint32_t) gguf_get_val_i8 (ctx, id); return true;
        case GGUF_TYPE_UINT16: out = gguf_get_val_u16(ctx, id); return true;
        case GGUF_TYPE_INT16:  out = (uint32_t) gguf_get_val_i16(ctx, id); return true;
        case GGUF_TYPE_UINT32: out = gguf_get_val_u32(ctx, id); return true;
        case GGUF_TYPE_INT32:  out = (uint32_t) gguf_get_val_i32(ctx, id); return true;
        case GGUF_TYPE_UINT64: out = (uint32_t) gguf_get_val_u64(ctx, id); return true;
        case GGUF_TYPE_INT64:  out = (uint32_t) gguf_get_val_i64(ctx, id); return true;
        default: return false;
    }
}

// smallest value above 1 in a numeric metadata array (the QSA compress ratio; 0 if absent)
static bool autotune_gguf_arr_u32_min_above_one(const struct gguf_context * ctx, const std::string & key, uint32_t & out) {
    const int64_t id = gguf_find_key(ctx, key.c_str());
    if (id < 0 || gguf_get_kv_type(ctx, id) != GGUF_TYPE_ARRAY) {
        return false;
    }

    const enum gguf_type et = gguf_get_arr_type(ctx, id);
    const int64_t n = gguf_get_arr_n(ctx, id);
    const void * data = gguf_get_arr_data(ctx, id);

    bool found = false;
    uint32_t best = 0;
    for (int64_t i = 0; i < n; ++i) {
        uint32_t v = 0;
        switch (et) {
            case GGUF_TYPE_UINT8:  v = ((const uint8_t  *) data)[i]; break;
            case GGUF_TYPE_INT8:   v = (uint32_t) ((const int8_t *) data)[i]; break;
            case GGUF_TYPE_UINT16: v = ((const uint16_t *) data)[i]; break;
            case GGUF_TYPE_INT16:  v = (uint32_t) ((const int16_t *) data)[i]; break;
            case GGUF_TYPE_UINT32: v = ((const uint32_t *) data)[i]; break;
            case GGUF_TYPE_INT32:  v = (uint32_t) ((const int32_t *) data)[i]; break;
            case GGUF_TYPE_UINT64: v = (uint32_t) ((const uint64_t *) data)[i]; break;
            case GGUF_TYPE_INT64:  v = (uint32_t) ((const int64_t  *) data)[i]; break;
            default: return false;
        }
        if (v > 1) {
            best = found ? std::min(best, v) : v;
            found = true;
        }
    }

    if (found) {
        out = best;
    }
    return found;
}

// largest value in a per-block numeric metadata array (the attention head count; 0 if absent)
static bool autotune_gguf_arr_u32_max(const struct gguf_context * ctx, const std::string & key, uint32_t & out) {
    const int64_t id = gguf_find_key(ctx, key.c_str());
    if (id < 0 || gguf_get_kv_type(ctx, id) != GGUF_TYPE_ARRAY) {
        return false;
    }

    const enum gguf_type et = gguf_get_arr_type(ctx, id);
    const int64_t n = gguf_get_arr_n(ctx, id);
    const void * data = gguf_get_arr_data(ctx, id);

    bool found = false;
    uint32_t best = 0;
    for (int64_t i = 0; i < n; ++i) {
        uint32_t v = 0;
        switch (et) {
            case GGUF_TYPE_UINT8:  v = ((const uint8_t  *) data)[i]; break;
            case GGUF_TYPE_INT8:   v = (uint32_t) ((const int8_t *) data)[i]; break;
            case GGUF_TYPE_UINT16: v = ((const uint16_t *) data)[i]; break;
            case GGUF_TYPE_INT16:  v = (uint32_t) ((const int16_t *) data)[i]; break;
            case GGUF_TYPE_UINT32: v = ((const uint32_t *) data)[i]; break;
            case GGUF_TYPE_INT32:  v = (uint32_t) ((const int32_t *) data)[i]; break;
            case GGUF_TYPE_UINT64: v = ((const uint64_t *) data)[i]; break;
            case GGUF_TYPE_INT64:  v = (uint32_t) ((const int64_t  *) data)[i]; break;
            default: return false;
        }
        if (v > 0) {
            best = found ? std::max(best, v) : v;
            found = true;
        }
    }

    if (found) {
        out = best;
    }
    return found;
}

bool common_autotune_read_model_info(const std::vector<std::string> & paths, common_autotune_model_info & info) {
    info = common_autotune_model_info();

    std::map<int64_t, uint64_t> layer_exps; // trunk routed-expert bytes per block

    for (const std::string & path : paths) {
        struct gguf_init_params params = {
            /*.no_alloc =*/ true,
            /*.ctx      =*/ nullptr,
        };
        struct gguf_context * gguf_ctx = gguf_init_from_file(path.c_str(), params);
        if (gguf_ctx == nullptr) {
            continue;
        }

        const int64_t n_tensors = gguf_get_n_tensors(gguf_ctx);

        if (info.arch.empty()) {
            const int64_t arch_id = gguf_find_key(gguf_ctx, "general.architecture");
            if (arch_id < 0 || gguf_get_kv_type(gguf_ctx, arch_id) != GGUF_TYPE_STRING) {
                gguf_free(gguf_ctx);
                continue;
            }
            info.arch = gguf_get_val_str(gguf_ctx, arch_id);

            const std::string & a = info.arch;
            uint32_t v = 0;
            if (autotune_gguf_type_u32(gguf_ctx, a + ".block_count", v)) {
                info.n_block = (int32_t) v;
            }
            if (autotune_gguf_type_u32(gguf_ctx, a + ".expert_count", v)) {
                info.n_expert = (int32_t) v;
            }
            if (autotune_gguf_type_u32(gguf_ctx, a + ".expert_used_count", v)) {
                info.n_expert_used = (int32_t) v;
            }
            if (autotune_gguf_type_u32(gguf_ctx, a + ".nextn_predict_layers", v)) {
                info.n_nextn = (int32_t) v;
            }
            if (autotune_gguf_type_u32(gguf_ctx, a + ".context_length", v)) {
                info.n_ctx_train = v;
            }
            // inkling2-style relative bias: its gathered [n_head, n_kv, n_tokens] f32 tensor is
            // the only graph term that scales with the context and the ubatch at once
            if (autotune_gguf_type_u32(gguf_ctx, a + ".attention.relative_length", v)) {
                info.n_relative = v;
            }
            if (!autotune_gguf_type_u32(gguf_ctx, a + ".attention.head_count", v)) {
                autotune_gguf_arr_u32_max(gguf_ctx, a + ".attention.head_count", info.n_head_max);
            } else {
                info.n_head_max = v;
            }
            if (autotune_gguf_type_u32(gguf_ctx, a + ".attention.indexer.key_length", v)) {
                info.indexer_head_size = v;
            }
            if (autotune_gguf_type_u32(gguf_ctx, a + ".attention.indexer.head_count", v)) {
                info.indexer_n_head = v;
            }
            if (autotune_gguf_type_u32(gguf_ctx, a + ".attention.indexer.top_k", v)) {
                info.indexer_top_k = v;
            }
            autotune_gguf_arr_u32_min_above_one(gguf_ctx, a + ".attention.compress_ratios", info.indexer_kpool);
        }

        for (int64_t i = 0; i < n_tensors; ++i) {
            const char * name = gguf_get_tensor_name(gguf_ctx, i);
            const size_t size = gguf_get_tensor_size(gguf_ctx, i);
            info.file_bytes += size;

            const std::string sname = name;
            if (sname.find("blk.") != 0) {
                if (sname == "output.weight") {
                    info.output_type  = gguf_get_tensor_type(gguf_ctx, i);
                    const int64_t * ne = gguf_get_tensor_ne(gguf_ctx, i);
                    info.output_elems = (uint64_t) ne[0] * (uint64_t) ne[1];
                } else if (sname == "token_embd.weight") {
                    // tied output: the model has no output.weight, the draft head copy
                    // dequantizes and re-quantizes tok_embd instead (Qwen4 ships this way;
                    // measured Qwen4 draft steps 4-9 ms without a copy vs 1.3-1.5 with)
                    if (info.output_elems == 0) {
                        info.output_type  = gguf_get_tensor_type(gguf_ctx, i);
                        const int64_t * ne = gguf_get_tensor_ne(gguf_ctx, i);
                        info.output_elems = (uint64_t) ne[0] * (uint64_t) ne[1];
                    }
                }
                continue;
            }

            int il = -1;
            if (sscanf(sname.c_str(), "blk.%d.", &il) != 1) {
                il = -1;
            }
            const bool mtp = il >= 0 && info.n_nextn > 0 && il >= info.n_block - info.n_nextn;
            if (mtp) {
                // the MTP weights are skipped when MTP is off (load_mtp), so charge them to the draft
                info.mtp_bytes += size;
            }

            if (sname.find("_exps") != std::string::npos) {
                info.expert_bytes += size;
                if (!mtp && il >= 0) {
                    layer_exps[il] += size;
                }
                continue;
            }

            if (sname.find(".indexer.k_proj.weight") != std::string::npos) {
                const int64_t * ne = gguf_get_tensor_ne(gguf_ctx, i);
                if (mtp) {
                    // the cached row is raw key | pooled key
                    info.mtp_indexer_tok_elems += 2 * (uint64_t) ne[1];
                } else {
                    info.indexer_layers++;
                    if (info.indexer_head_size == 0) {
                        info.indexer_head_size = (uint32_t) ne[1];
                    }
                }
            }

            // the per-token KV size is the output size of the K/V projections of every attention
            // block: this is layout independent, blocks without attention (SSM/delta-net) have none
            static const char * const kv_names[] = {
                ".attn_k.weight", ".attn_v.weight",
            };
            for (const char * suffix : kv_names) {
                const size_t pos = sname.find(suffix);
                if (pos != std::string::npos && pos + strlen(suffix) == sname.size()) {
                    const int64_t * ne = gguf_get_tensor_ne(gguf_ctx, i);
                    info.kv_tok_elems += (uint64_t) ne[1];
                    if (strcmp(suffix, ".attn_k.weight") == 0) {
                        info.kv_k_tok_elems += (uint64_t) ne[1];
                    } else {
                        info.kv_v_tok_elems += (uint64_t) ne[1];
                    }
                    if (mtp) {
                        info.mtp_tok_elems += (uint64_t) ne[1];
                    }
                }
            }
        }

        gguf_free(gguf_ctx);
    }

    if (info.arch.empty() || info.n_block <= 0) {
        return false;
    }

    info.n_layer = std::max(0, info.n_block - info.n_nextn);

    // the placement moves whole layers, so the average expert layer converts the draft footprint
    // into displaced layers; the maximum is kept for logging and for the worst case
    if (!layer_exps.empty()) {
        uint64_t sum = 0;
        for (const auto & [il, bytes] : layer_exps) {
            (void) il;
            sum += bytes;
            info.expert_layer_bytes_max = std::max(info.expert_layer_bytes_max, bytes);
        }
        info.expert_layer_bytes = sum / layer_exps.size();
    }

    info.dense_bytes = info.file_bytes > info.expert_bytes ? info.file_bytes - info.expert_bytes : 0;
    info.ok = info.file_bytes > 0;
    return info.ok;
}

uint64_t common_autotune_draft_head_bytes(const common_autotune_model_info & info, ggml_type type) {
    if (info.output_elems == 0 || type == GGML_TYPE_COUNT) {
        return 0;
    }
    const int64_t blck = ggml_blck_size(type);
    if (blck <= 0 || (int64_t) info.output_elems % blck != 0) {
        return 0;
    }
    return info.output_elems / (uint64_t) blck * ggml_type_size(type);
}

//
// helpers
//

static bool autotune_spec_is_default(const common_params & params) {
    return params.speculative.types == std::vector<enum common_speculative_type>{COMMON_SPECULATIVE_TYPE_NONE};
}

static bool autotune_has_placement_overrides(const common_params & params) {
    for (const auto & o : params.tensor_buft_overrides) {
        if (o.pattern != nullptr) {
            return true;
        }
    }
    return false;
}

// a multimodal projector is configured; the caller resolves -hf before this runs
static bool autotune_has_vision(const common_params & params) {
    return !params.no_mmproj && (!params.mmproj.path.empty() || !params.mmproj.url.empty());
}

// the best device the model will use (the loader prefers discrete GPUs and drops the iGPU when
// a discrete GPU exists, see llama_prepare_model_devices)
static ggml_backend_dev_t autotune_best_device(size_t * total, size_t * free) {
    ggml_backend_dev_t best = nullptr;
    int best_type = 3;
    size_t best_total = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const enum ggml_backend_dev_type type = ggml_backend_dev_type(dev);
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            continue;
        }
        const int rank = type == GGML_BACKEND_DEVICE_TYPE_GPU ? 0 : 1;
        size_t dfree = 0;
        size_t dtotal = 0;
        ggml_backend_dev_memory(dev, &dfree, &dtotal);
        if (dtotal == 0) {
            continue;
        }
        if (best == nullptr || rank < best_type || (rank == best_type && dtotal > best_total)) {
            best = dev;
            best_type = rank;
            best_total = dtotal;
            if (total) { *total = dtotal; }
            if (free)  { *free  = dfree; }
        }
    }
    return best;
}

// KV bytes for the whole context at the given type. the type sizes are expressed per element.
static uint64_t autotune_kv_bytes(const common_autotune_model_info & info, ggml_type type, uint32_t n_ctx) {
    if (info.kv_tok_elems == 0 || n_ctx == 0) {
        return 0;
    }
    const int64_t blck = ggml_blck_size(type);
    const int64_t size = ggml_type_size(type);
    if (blck <= 0) {
        return 0;
    }
    return (uint64_t) info.kv_tok_elems * size / (uint64_t) blck * n_ctx;
}

// bytes for one half of the cache at the given type; -1 means "unknown, use half of the total"
static uint64_t autotune_kv_half_bytes(uint64_t elems, ggml_type type, uint32_t n_ctx) {
    if (elems == 0 || n_ctx == 0) {
        return 0;
    }
    const int64_t blck = ggml_blck_size(type);
    const int64_t size = ggml_type_size(type);
    if (blck <= 0) {
        return 0;
    }
    return elems * (uint64_t) size / (uint64_t) blck * n_ctx;
}

// KV bytes for an asymmetric K/V cache (K and V can use different types), whole context.
static uint64_t autotune_kv_bytes_split(
        const common_autotune_model_info & info, ggml_type type_k, ggml_type type_v, uint32_t n_ctx) {
    if (info.kv_tok_elems == 0 || n_ctx == 0) {
        return 0;
    }
    if (info.kv_k_tok_elems == 0 && info.kv_v_tok_elems == 0) {
        // layout unknown: assume an even split
        return autotune_kv_half_bytes(info.kv_tok_elems / 2, type_k, n_ctx) +
               autotune_kv_half_bytes(info.kv_tok_elems / 2, type_v, n_ctx);
    }
    return autotune_kv_half_bytes(info.kv_k_tok_elems, type_k, n_ctx) +
           autotune_kv_half_bytes(info.kv_v_tok_elems, type_v, n_ctx);
}

// --- speculative decoding cost model ---------------------------------------
//
// A round without speculation costs V(1) = a + b: a is the fixed part of the round (attention,
// host/device handoff, sampling) and b the marginal row cost (host experts). With draft depth d
// and expected accepted length L, a round costs d*D + V(L) and returns L tokens, so speculation
// pays when L*V(1) > d*D + V(L).
//
// A block-sparse indexer (Qwen4 QSA) adds a per-row scan of n_ctx/kpool pools. That term scales
// with L exactly like b, so it cannot be amortized by drafting and it lowers the speculative
// gain. On the memory side the draft context's KV is O(n_ctx), its reserved graph is
// O(n_ctx * draft_ubatch), and its head copy and NextN weights are fixed costs.
//
// The fit moves whole expert layers. Every layer pushed off the device by the draft memory costs
// roughly MTP_LAYER_GAIN of TG at long context, so the draft may displace at most
//
//     allowed = (MTP_MIN_GAIN / MTP_LAYER_GAIN) * (1 - indexer_share)
//
// expert layers. MTP_MIN_GAIN is the minimum gain that justifies the extra complexity and the
// risk; MTP_LAYER_GAIN is the measured relative TG of one expert layer on the reference machine
// (16.5 -> 16.1 t/s at 1M). Both are hardware/placement aggregates, not model facts.
static constexpr double AUTOTUNE_MTP_MIN_GAIN   = 0.08;
static constexpr double AUTOTUNE_MTP_LAYER_GAIN = 0.023;

static double autotune_type_bytes_per_elem(ggml_type type) {
    const int64_t blck = ggml_blck_size(type);
    if (blck <= 0) {
        return 1.0;
    }
    return (double) ggml_type_size(type) / blck;
}

// the MTP draft context never processes more than n_max + 1 tokens per sequence
static uint32_t autotune_draft_ubatch(int32_t n_max, uint32_t n_streams) {
    const uint64_t need = (uint64_t) std::max(1, n_max + 1) * std::max<uint32_t>(1, n_streams);
    uint32_t ub = 8;
    while (ub < need && ub < 256) {
        ub *= 2;
    }
    return ub;
}

struct autotune_mtp_cost {
    uint64_t draft_bytes      = 0;
    uint64_t reserve_bytes    = 0;
    double   displaced_layers = 0.0;
    double   indexer_share    = 0.0;
    double   allowed_layers   = 0.0;
    bool     kv_host_visible  = false;
    bool     verify_limited   = false; // the target verify compute is O(ctx) and competes for the device
    bool     verify_window_limited = false; // windowed draft at a target much longer than the window
    bool     fits             = true;
};

static autotune_mtp_cost autotune_eval_mtp(
        const common_autotune_model_info & info,
        uint32_t n_ctx,
        uint32_t n_ctx_target,
        uint32_t n_streams,
        size_t dev_total,
        ggml_type kv_type_k,
        ggml_type kv_type_v,
        uint32_t ub_draft,
        uint64_t head_bytes) {
    autotune_mtp_cost c;

    // the draft context's KV cache: f16, one MTP block, O(n_ctx)
    const uint64_t kv     = info.mtp_tok_elems         * 2ull * n_ctx * n_streams;
    const uint64_t idx_kv = info.mtp_indexer_tok_elems * 2ull * n_ctx * n_streams;

    // the reserved 2048-token graph of the target is what made the draft expensive before the
    // ubatch cap; now the reserve is O(n_ctx * draft_ubatch)
    const uint64_t n_pool    = info.indexer_kpool > 0 ? (uint64_t) n_ctx / info.indexer_kpool : 0;
    const uint64_t mask      = (uint64_t) n_ctx * ub_draft * 2ull * n_streams;
    const uint64_t pool_mask = n_pool * ub_draft * 2ull * n_streams;
    const uint64_t score     = n_pool * ub_draft * 4ull * n_streams;
    c.reserve_bytes = mask + pool_mask + score;

    c.draft_bytes = kv + idx_kv + c.reserve_bytes + head_bytes + info.mtp_bytes;

    // the same quarter-device rule that moves a large target cache to host-visible memory applies
    // to the draft: once its attention KV no longer fits device-local memory, the draft competes
    // with the target's host cache and page cache for bandwidth. Prefill collapses (measured at
    // 1M: Qwen4 PP 87.7 -> 35.0 with MTP, Qwen3.6 fails to allocate the MTP context at all), so
    // the conservative default is off. A forced --spec-type draft-mtp still works where it fits.
    c.kv_host_visible = dev_total > 0 && kv > dev_total / 4;

    // QSA target verify compute: with the main KV device-local, the per-token selection and
    // pool buffers are O(n_ctx) and every extra verify row pays them. On the reference 8 GiB
    // device that leaves enough room for MTP up to ~128K; past that the verify compute
    // displaces target experts (measured 256K: 2176 -> 3276 MiB, TG 15.4 -> 11.7) and
    // speculation loses. When the main KV is host-visible the verify buffers are host too,
    // so the cap does not apply (1M is the regime where the windowed MTP wins).
    if (dev_total > 0) {
        const uint64_t kv_main = autotune_kv_bytes_split(info, kv_type_k, kv_type_v, n_ctx_target);
        const bool kv_main_device = kv_main <= dev_total / 4;
        // one 4K-token block of slack keeps the measured-good 128K point inside
        const uint64_t cap_idx  = dev_total / MiB * 16 + 4096; // QSA: ~131K on the reference device
        const uint64_t cap_attn = dev_total / MiB * 32 + 4096; // dense attention: ~262K
        if (info.indexer_layers > 0) {
            // the sparse selection buffers are host-side when the main KV is host-visible
            c.verify_limited = kv_main_device && n_ctx_target > cap_idx;
            // ...but host-side buffers are not free: a windowed draft at a very long target
            // pays the target's QSA scan per verify row while the draft sees only the window.
            // measured on Qwen4-35B at 1M (window 8192, ub 256): 19.3 TG without MTP vs 10.9
            // with it. once the window covers less than 1/64 of the target, speculation loses.
            if (n_ctx_target >= 64ull * std::max<uint32_t>(1, n_ctx)) {
                c.verify_limited = true;
                c.verify_window_limited = true;
            }
        } else {
            // a dense [n_kv, n_outputs] verify mask is device-local and O(ctx)
            c.verify_limited = n_ctx_target > cap_attn;
        }
    }

    const double expert_layer = (double) info.expert_layer_bytes;
    if (expert_layer <= 0.0) {
        // no routed experts (or unknown layout): no displacement model, keep the previous rule
        c.fits = !c.kv_host_visible && !c.verify_limited;
        return c;
    }
    c.displaced_layers = (double) c.draft_bytes / expert_layer;

    // indexer per-row bytes versus host-expert per-row bytes. The indexer scan reads the pooled
    // keys of every pool, once per query row, so it is not amortized by a larger verify batch.
    const uint64_t c_idx = (uint64_t) info.indexer_layers * n_pool * info.indexer_head_size *
        autotune_type_bytes_per_elem(kv_type_k);
    const double b_row = (double) info.n_layer * std::max(1, info.n_expert_used) *
        (expert_layer / std::max(1, info.n_expert));
    c.indexer_share = (c_idx + b_row) > 0.0 ? (double) c_idx / ((double) c_idx + b_row) : 0.0;

    c.allowed_layers = std::max(1.0,
            (AUTOTUNE_MTP_MIN_GAIN / AUTOTUNE_MTP_LAYER_GAIN) * (1.0 - c.indexer_share));
    c.fits = !c.kv_host_visible && !c.verify_limited && c.displaced_layers <= c.allowed_layers;

    return c;
}

//
// phase 1: policy that must be known before the model/context are created
//

void common_autotune_apply(common_params & params, llama_example ex) {
    if (!params.auto_tune) {
        return;
    }
    if (params.model.path.empty()) {
        return;
    }
    if (autotune_has_placement_overrides(params)) {
        LOG_INF("%s: auto-tune: placement set explicitly, leaving the configuration alone\n", __func__);
        return;
    }

    common_autotune_model_info info;
    if (!common_autotune_read_model_info(params.model.get_paths(), info)) {
        LOG_WRN("%s: auto-tune: could not read the model metadata\n", __func__);
        return;
    }

    size_t dev_total = 0;
    size_t dev_free  = 0;
    ggml_backend_dev_t dev = autotune_best_device(&dev_total, &dev_free);

    size_t host_free  = 0;
    size_t host_total = 0;
    {
        ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (cpu != nullptr) {
            ggml_backend_dev_memory(cpu, &host_free, &host_total);
            (void) host_free; // only the total prices the caches; the free reading is noise at load time
        }
    }

    const bool ctx_set = params.n_ctx > 0;
    const uint32_t n_ctx = ctx_set ? (uint32_t) params.n_ctx : info.n_ctx_train;
    // n_ctx is per sequence; without a unified cache the KV cache holds one sequence per slot
    const uint32_t n_streams = params.kv_unified ? 1 : (uint32_t) std::max(1, params.n_parallel);

    LOG_INF("%s: model %s, %d blocks (%d experts, %d NextN), native ctx %u\n",
            __func__, info.arch.c_str(), info.n_block, info.n_expert, info.n_nextn, info.n_ctx_train);
    if (dev) {
        LOG_INF("%s: device %s, %zu MiB total, %zu MiB free\n",
                __func__, ggml_backend_dev_name(dev), dev_total / MiB, dev_free / MiB);
    }

    const bool host_experts = dev_total > 0 && info.file_bytes > dev_total;
    params.auto_tune_host_experts = host_experts;

    // an explicit -ngl that asks for every layer defeats the fit: common_fit_params aborts when
    // mparams->n_gpu_layers differs from its default (common/fit.cpp), and the loader then places
    // the whole model on the device. on a model larger than the device that is WDDM paging:
    // measured Qwen3.6-35B 256K TG 27.6 -> 6.7 t/s and Qwen4-35B 16.1 -> 5.4 t/s with -ngl 99.
    // "all layers" means the same thing as the loader default, so let the fit decide the expert
    // placement instead. an explicit -ncmoe/-ot still wins: it returns early above.
    if (host_experts && (params.n_gpu_layers >= (int32_t) info.n_block || params.n_gpu_layers <= -2)) {
        LOG_WRN("%s: -ngl %d asks for all %d layers but the model (%zu MiB) is larger than the device "
                "(%zu MiB); letting --fit place the expert layers instead of paging the whole model\n",
                __func__, params.n_gpu_layers, info.n_block, info.file_bytes / MiB, dev_total / MiB);
        params.n_gpu_layers = -1;
    }

    // --- server slots ------------------------------------------------------
    // with host experts the per-slot contexts compete for the device compute buffers. on the
    // reference 8 GiB device at 256K the default 4 unified slots cost ~25% TG and ~25% PP
    // (36.4 TG / 650 PP with one slot vs 27.6 / 493 with four), and the first image request
    // slows every later text request on the other slots by ~30%. one slot is the single-user
    // optimum; -np restores the concurrency explicitly.
    if (ex == LLAMA_EXAMPLE_SERVER && params.n_parallel == -1 && host_experts) {
        params.n_parallel = 1;
        LOG_INF("%s: one server slot (n_parallel auto, host-expert model)\n", __func__);
    }

    // --- KV cache type -----------------------------------------------------
    // K and V are quantized separately. K feeds the attention scores and is the sensitive half;
    // V is averaged by the softmax and tolerates q4_0. measured on Qwen3.6 (PPL, q8_0/q8_0 =
    // 4.8838 at c4096, 6.7507 at c512):
    //   c4096: q4/q4 4.9160 (+0.66%, fails the 0.5% gate), q5_1/q4 4.8940 (+0.21%),
    //          q8_0/q4 4.8821 (-0.03%), f16/q4 4.8900 (+0.13%), q8_0/q8_0 4.8838
    //   c512:  q4/q4 +0.32%, q5_1/q4 +0.09%, q8_0/q4 +0.18%
    // so spend the budget on K and keep V at q4_0. stay device-local (under 1/4 of the device)
    // when possible; otherwise spend the host RAM left by the weights on K.
    if (params.cache_type_k == GGML_TYPE_F16 && params.cache_type_v == GGML_TYPE_F16) {
        const ggml_type v_type = GGML_TYPE_Q4_0;
        const ggml_type k_candidates[] = { GGML_TYPE_Q8_0, GGML_TYPE_Q5_1, GGML_TYPE_Q4_0 };
        ggml_type k_type   = GGML_TYPE_Q4_0;
        uint64_t  kv_bytes = 0;
        bool      chosen   = false;
        if (ctx_set && info.kv_tok_elems > 0) {
            if (dev_total > 0) {
                const uint64_t dev_budget = dev_total / 4;
                for (ggml_type cand : k_candidates) {
                    const uint64_t bytes = autotune_kv_bytes_split(info, cand, v_type, n_ctx) * n_streams;
                    if (bytes <= dev_budget) {
                        k_type = cand; kv_bytes = bytes; chosen = true; break;
                    }
                }
            }
            if (!chosen && host_total > 0 && info.file_bytes > 0) {
                // the cache is host-visible: keep the RAM left by the weights for the page cache
                // and the runtime/compute. 2.5 GiB is what the WDDM candidate list needs on this
                // machine: Qwen4-35B (31.5 GiB of weights) at 1M with a 7.05 GiB q5_1-K pair
                // intermittently failed context init (vk::Queue::submit: ErrorOutOfDeviceMemory),
                // while q4_0 (6.04 GiB) is stable; Qwen3.6-35B (21.3 GiB) keeps q5_1 at 1M.
                // also cap the host-visible allocation itself: an 8.7 GiB q8_0-K pair at 1M is
                // rejected outright.
                const uint64_t reserve = 2560ull * MiB;
                const uint64_t host_budget = host_total > info.file_bytes + reserve
                    ? host_total - info.file_bytes - reserve : 0;
                const uint64_t host_kv_cap = 7ull * 1024 * MiB;
                for (ggml_type cand : k_candidates) {
                    const uint64_t bytes = autotune_kv_bytes_split(info, cand, v_type, n_ctx) * n_streams;
                    if (bytes <= host_budget && (bytes <= host_kv_cap || cand == GGML_TYPE_Q4_0)) {
                        k_type = cand; kv_bytes = bytes; chosen = true; break;
                    }
                }
            }
            if (!chosen) {
                kv_bytes = autotune_kv_bytes_split(info, k_type, v_type, n_ctx) * n_streams;
            }
        } else {
            k_type   = GGML_TYPE_Q8_0;
            kv_bytes = autotune_kv_bytes_split(info, k_type, v_type, n_ctx) * n_streams;
        }
        // a device-local asymmetric cache pays for its extra K bytes with expert layers:
        // measured Qwen4 q8/q4 at 128K -8.5% and q5_1/q4 at 256K -30% vs q4/q4, while the decode
        // kernel itself is free (same TG at a fixed placement, 256K). at short context the extra
        // bytes are negligible and q8/q4 was +6% (32K). keep uniform q4_0 in the 128K..256K band
        // until the fit accounts for the mixed-type compute reserve; host-visible caches (very
        // long context) keep the asymmetric pair (measured free at 1M).
        if (chosen && ctx_set && n_ctx > 65536 && dev_total > 0 &&
                kv_bytes <= dev_total / 4) {
            k_type   = GGML_TYPE_Q4_0;
            kv_bytes = autotune_kv_bytes_split(info, k_type, v_type, n_ctx) * n_streams;
        }
        params.cache_type_k = k_type;
        params.cache_type_v = v_type;
        LOG_INF("%s: KV cache K %s / V %s (%.0f MiB at ctx %u x %u seqs)\n", __func__,
                ggml_type_name(k_type), ggml_type_name(v_type), kv_bytes / (double) MiB, n_ctx, n_streams);
    }

    // --- multimodal projector placement ------------------------------------
    // an offloaded projector is charged against the device budget (see the server's
    // fit_extra_mem), so it displaces expert layers. measured on the reference 8 GiB device
    // with a Q8_0 projector and one slot:
    //   4K/32K:  GPU projector costs <=8% TG and makes images ~1.5x faster (88 vs 56 t/s)
    //   128K/256K: GPU projector costs 31-34% TG (25.3 vs 36.2, 23.5 vs 34.9) for 1.3-1.4x
    //             image speed, so the CPU keeps the text-optimal placement.
    // the KV cache is a good proxy for how much of the device is left for the projector;
    // above ~5% of the device the expert layers win. explicit flags always win.
    if (autotune_has_vision(params) && !params.mmproj_offload_explicit && host_experts) {
        const uint64_t kv_bytes = autotune_kv_bytes_split(info, params.cache_type_k, params.cache_type_v, n_ctx) * n_streams;
        if (kv_bytes > 0 && kv_bytes * 20 > dev_total) {
            params.mmproj_use_gpu = false;
            params.mmproj_device  = nullptr;
            LOG_INF("%s: vision projector on the CPU (KV %.0f MiB is >5%% of the device; "
                    "on the GPU it costs expert layers)\n", __func__, kv_bytes / (double) MiB);
        } else {
            LOG_INF("%s: vision projector on the GPU (KV %.0f MiB is <=5%% of the device)\n",
                    __func__, kv_bytes / (double) MiB);
        }
    }

    // --- MTP speculative decoding -----------------------------------------
    const bool spec_supported = ex == LLAMA_EXAMPLE_CLI || ex == LLAMA_EXAMPLE_SERVER ||
                                ex == LLAMA_EXAMPLE_COMPLETION || ex == LLAMA_EXAMPLE_SPECULATIVE;
    bool mtp_cost_reserved = false;
    if (spec_supported && autotune_spec_is_default(params) && info.has_mtp()) {
        const int32_t n_max = (n_ctx <= 8192) ? 5 : 3;

        // a draft-only q4_0 copy of the output head: the target still verifies every token with
        // its exact head, so the output is unchanged and the draft step gets ~1.9x cheaper.
        const char * env_head = getenv("LLAMA_SPEC_DRAFT_HEAD_QUANT");
        const ggml_type out = info.output_type;
        const bool out_ok = out == GGML_TYPE_Q8_0 || out == GGML_TYPE_Q6_K || out == GGML_TYPE_Q5_K ||
                            out == GGML_TYPE_Q4_K || out == GGML_TYPE_Q5_0 || out == GGML_TYPE_Q5_1 ||
                            out == GGML_TYPE_Q4_0 || out == GGML_TYPE_F16  || out == GGML_TYPE_BF16;
        ggml_type head_quant = params.speculative.draft.head_quant;
        if (env_head == nullptr && out_ok && head_quant == GGML_TYPE_COUNT) {
            // match the copy to the source precision: a q4_0 copy of a q8_0 head measured
            // +7% TG with unchanged acceptance (R17), while a q4_0 copy of Qwen4's q6_K head
            // dropped the draft's own acceptance (0.688 -> 0.614, R6's "pay twice" trap) and
            // cost more than it saved. A q5_1 copy of the q6_K head proposed the exact same
            // draft tokens (identical acceptance counts) and saved ~0.5 ms per draft call.
            head_quant = out == GGML_TYPE_Q8_0 ? GGML_TYPE_Q4_0 : GGML_TYPE_Q5_1;
        }
        const uint64_t head_bytes = head_quant != GGML_TYPE_COUNT
            ? common_autotune_draft_head_bytes(info, head_quant)
            : 0;

        const bool ub_explicit = params.speculative.draft.n_ubatch > 0;
        const uint32_t ub_draft = ub_explicit
            ? (uint32_t) params.speculative.draft.n_ubatch
            : (n_ctx > 8192
                ? autotune_draft_ubatch(n_max, n_streams)
                : (uint32_t) std::max(1, params.n_ubatch));

        // the draft only predicts the next few tokens: cap its KV to a recent window instead
        // of mirroring the whole target context. this is what keeps MTP affordable at 1M.
        int32_t win = params.speculative.draft.n_ctx_window;
        if (win <= 0 && n_ctx > 8192) {
            win = 8192;
        }
        const uint32_t n_ctx_draft = win > 0 && (uint32_t) win < n_ctx ? (uint32_t) win : n_ctx;

        const autotune_mtp_cost cost = autotune_eval_mtp(info, n_ctx_draft, n_ctx, n_streams, dev_total,
                params.cache_type_k, params.cache_type_v, ub_draft, head_bytes);

        LOG_INF("%s: MTP cost model: draft %.0f MiB (KV %.0f at window %u + indexer KV %.0f + reserve %.0f + "
                "head %.0f + NextN weights %.0f), displaces %.1f expert layers (%.0f MiB each), "
                "indexer share %.2f, allowed %.1f, draft KV %s, verify %s\n", __func__,
                cost.draft_bytes / (double) MiB,
                info.mtp_tok_elems * 2.0 * n_ctx_draft * n_streams / (double) MiB, n_ctx_draft,
                info.mtp_indexer_tok_elems * 2.0 * n_ctx_draft * n_streams / (double) MiB,
                cost.reserve_bytes / (double) MiB,
                head_bytes / (double) MiB,
                info.mtp_bytes / (double) MiB,
                cost.displaced_layers, info.expert_layer_bytes / (double) MiB,
                cost.indexer_share, cost.allowed_layers,
                cost.kv_host_visible ? "host-visible" : "device-local",
                cost.verify_limited ? "over device budget" : "ok");

        // a CPU-only run has no placement to protect: keep the previous behavior
        if (cost.fits || dev == nullptr) {
            params.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
            params.speculative.draft.n_max = n_max;
            mtp_cost_reserved = true;
            if (!ub_explicit && n_ctx > 8192) {
                params.speculative.draft.n_ubatch = ub_draft;
            }
            if (params.speculative.draft.n_ctx_window == 0 && win > 0 && (uint32_t) win < n_ctx) {
                params.speculative.draft.n_ctx_window = win;
            }
            if (head_quant != GGML_TYPE_COUNT && params.speculative.draft.head_quant == GGML_TYPE_COUNT) {
                params.speculative.draft.head_quant = head_quant;
                LOG_INF("%s: draft head %s copy (%.0f MiB) for MTP\n", __func__,
                        ggml_type_name(head_quant), head_bytes / (double) MiB);
            }
            LOG_INF("%s: MTP speculative decoding, draft depth %d, draft ubatch %u\n",
                    __func__, n_max, ub_draft);
        } else if (cost.kv_host_visible) {
            LOG_INF("%s: MTP disabled: the draft KV no longer fits device-local memory and would "
                    "compete with the target's host cache/page cache; pass --spec-type draft-mtp "
                    "to force it\n", __func__);
        } else if (cost.verify_window_limited) {
            LOG_INF("%s: MTP disabled: the target (%u) is more than 64x the draft window (%u), so "
                    "every verify row pays the full QSA scan while the draft sees only the window; "
                    "measured Qwen4 1M 19.3 TG without MTP vs 10.9 with it. pass --spec-type "
                    "draft-mtp to force it\n", __func__, n_ctx, n_ctx_draft);
        } else if (cost.verify_limited) {
            LOG_INF("%s: MTP disabled: the verify compute grows with ctx and would displace target "
                    "experts here; pass --spec-type draft-mtp to force it\n", __func__);
        } else {
            LOG_INF("%s: MTP disabled: the draft context would displace %.1f expert layers "
                    "(allowed %.1f at indexer share %.2f); pass --spec-type draft-mtp to force it\n",
                    __func__, cost.displaced_layers, cost.allowed_layers, cost.indexer_share);
        }
    }

    // the copy is allocated next to the draft context, after the fit has already filled the
    // device down to its margin. without reserving it, the fit leaves no room and the extra
    // allocation pushes the device into WDDM paging: measured at 4K, the same placement with
    // the unreserved copy loses ~20-25% TG (147 -> 182 ms/round) on every content. reserve it
    // like the projector, so the fit places one (partial) layer less instead. this also covers
    // an explicit --spec-draft-head-quant, and the automatic q4_0 selection above.
    const bool spec_mtp = std::find(params.speculative.types.begin(), params.speculative.types.end(),
            COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();
    // a forced --spec-type draft-mtp skips the automatic branch above, which is also what
    // reserved the draft context through the fit. Without the reservation the fit fills the
    // device to its margin and the MTP context + NextN weights fail to initialize (measured
    // Qwen3.6 1M: ErrorOutOfDeviceMemory with MTP forced). Charge them to the fit like the copy.
    if (info.has_mtp() && spec_mtp && !mtp_cost_reserved && dev != nullptr) {
        const int32_t n_max = params.speculative.draft.n_max > 0 ? params.speculative.draft.n_max : 3;
        uint32_t ub_draft = params.speculative.draft.n_ubatch > 0
            ? (uint32_t) params.speculative.draft.n_ubatch
            : (n_ctx > 8192 ? autotune_draft_ubatch(n_max, n_streams)
                            : (uint32_t) std::max(1, params.n_ubatch));
        int32_t win = params.speculative.draft.n_ctx_window;
        if (win <= 0 && n_ctx > 8192) {
            win = 8192;
        }
        const uint32_t n_ctx_draft = win > 0 && (uint32_t) win < n_ctx ? (uint32_t) win : n_ctx;
        const autotune_mtp_cost cost = autotune_eval_mtp(info, n_ctx_draft, n_ctx, n_streams, dev_total,
                params.cache_type_k, params.cache_type_v, ub_draft, 0);
        if (cost.draft_bytes > 0) {
            params.fit_extra_mem.emplace_back(dev, (size_t) cost.draft_bytes);
            // the runtime applies the same defaults, so a forced MTP context gets the windowed KV
            // (a full-context draft KV at 1M is 2 GiB and fails to allocate)
            params.speculative.draft.n_max = n_max;
            if (params.speculative.draft.n_ubatch == 0) {
                params.speculative.draft.n_ubatch = ub_draft;
            }
            if (params.speculative.draft.n_ctx_window == 0) {
                params.speculative.draft.n_ctx_window = win;
            }
            LOG_INF("%s: reserving %.0f MiB for the forced MTP draft in the fit "
                    "(NextN weights + draft context, ubatch %u, window %u)\n", __func__,
                    cost.draft_bytes / (double) MiB, ub_draft, n_ctx_draft);
        }
    }
    if (info.has_mtp() && spec_mtp && params.speculative.draft.head_quant != GGML_TYPE_COUNT && dev != nullptr) {
        const uint64_t bytes = common_autotune_draft_head_bytes(info, params.speculative.draft.head_quant);
        if (bytes > 0) {
            params.auto_tune_draft_head_bytes = bytes;
            params.auto_tune_draft_head_dev   = dev;
            LOG_INF("%s: reserving %.0f MiB for the draft head copy in the fit\n", __func__,
                    bytes / (double) MiB);
        }
    }

    // --- prompt batch sizes ------------------------------------------------
    // short contexts: the smaller batch keeps the verify compute buffer small (measured +3-5%)
    // long contexts: large ubatches amortize the expert uploads over the prompt (~2x PP)
    if (!params.n_ubatch_explicit && !params.n_batch_explicit &&
            params.n_ubatch == 512 && params.n_batch == 2048) {
        if (ctx_set && params.n_ctx <= 8192) {
            params.n_ubatch = 512;
            params.n_batch  = 512;
        } else {
            params.n_ubatch = 2048;
            params.n_batch  = 2048;
        }
        params.auto_tune_batch = true;
        LOG_INF("%s: batch/ubatch %d/%d\n", __func__, params.n_batch, params.n_ubatch);

        // The dense QSA selection mask used to be [n_ctx, n_ubatch] f16 per indexer layer: at 1M a
        // 2048 ubatch reserved 4 GiB and the fit placed 0/42 layers on the GPU. The sparse index
        // list replaced it: what remains is the indexer score, [n_pool, n_ubatch] f32 plus the pool
        // mask f16, with n_pool capped by the reserve (LLAMA_QSA_RESERVE_POOL_CAP, 16384 pools =
        // 64K tokens) and the compact selection [indexer_top_k, n_ubatch] i32. Keep that under
        // 1/16 of the device, as before.
        if (info.indexer_layers > 0 && info.indexer_kpool > 0 && ctx_set && n_ctx > 262144 && dev_total > 0) {
            const uint64_t cap = dev_total / 16;
            const uint64_t pool_cap = std::min<uint64_t>((uint64_t) n_ctx / info.indexer_kpool, 16384);
            const uint64_t per_tok  = pool_cap*6 + (uint64_t) std::max<uint32_t>(info.indexer_top_k, 2048)*4 + 64;
            // PP favors a large ubatch here: with the KV in host-visible memory every prompt
            // pass uploads every host expert layer once (~14.6 GiB/pass), so doubling the
            // ubatch halves the upload bytes per token. Measured Qwen4 1M/10k: ub 2048 -> 4096
            // PP 436 -> 500 with TG unchanged; ub 8192 overruns the device and dies at the
            // first decode. Only raise when the KV has left device-local memory: at 256K the
            // larger reserve would displace device-local expert layers, and TG is worth more
            // than PP there. The cap check below still guards the raise (and Qwen3.6, which
            // has no indexer layers, is untouched by this branch and OOMs at 4096).
            const uint64_t kv_bytes = autotune_kv_bytes_split(
                    info, params.cache_type_k, params.cache_type_v, n_ctx) * n_streams;
            if (kv_bytes > dev_total / 4 && per_tok * 4096 <= cap) {
                params.n_ubatch = 4096;
                params.n_batch  = std::max<uint32_t>(params.n_batch, 4096);
            }
            while (params.n_ubatch > 64 && per_tok * params.n_ubatch > cap) {
                params.n_ubatch /= 2;
            }
            LOG_INF("%s: ubatch %u (QSA sparse mask reserve at ctx %u)\n", __func__, params.n_ubatch, n_ctx);
        }

        // inkling2: every full-attention layer gathers its relative bias into a
        // [n_head, n_kv, n_tokens] f32 tensor, so the graph reserve grows with the context and the
        // ubatch at the same time (n_kv is the number of cache cells). The graph keeps about two
        // of them live: measured at 256K with ub 128, the gathered bias is 3.22 GiB and the
        // Vulkan_Host compute reserve is 6.35 GiB. The default 2048 ubatch reserves 99 GiB there
        // and the context fails to allocate, so size the ubatch against the host RAM left by the
        // pinned weights and the KV cache. The cap does not bind at 4K/32K (384 MiB / 12.0 GiB).
        if (info.n_relative > 0 && info.n_head_max > 0 && ctx_set) {
            const uint64_t dev_share = std::min<uint64_t>(info.file_bytes, dev_total);
            const uint64_t host_weights = info.file_bytes - dev_share;
            const uint64_t kv_bytes = autotune_kv_bytes_split(
                    info, params.cache_type_k, params.cache_type_v, n_ctx) * n_streams;
            const uint64_t reserve = 2560ull * MiB;
            const uint64_t budget = host_total > host_weights + kv_bytes + reserve
                ? host_total - host_weights - kv_bytes - reserve : 0;

            // two live bias tensors per graph pass: the next layer's is built while the current
            // one is still read. n_kv is the total number of cells (all sequences share the pool).
            const uint64_t per_tok = 2ull * info.n_head_max * (uint64_t) n_ctx * n_streams * sizeof(float);
            const uint32_t ub_before = params.n_ubatch;
            while (params.n_ubatch > 64 && per_tok * params.n_ubatch > budget) {
                params.n_ubatch /= 2;
            }
            if (params.n_ubatch != ub_before) {
                LOG_INF("%s: ubatch %u (relative-position bias %.0f MiB at ctx %u, host budget %.0f MiB)\n",
                        __func__, params.n_ubatch, per_tok * params.n_ubatch / (double) MiB, n_ctx,
                        budget / (double) MiB);
                if (per_tok * params.n_ubatch > budget) {
                    LOG_WRN("%s: the relative-position bias needs %.0f MiB at the floor ubatch %u but "
                            "only %.0f MiB of host RAM is left; context creation may fail\n", __func__,
                            per_tok * params.n_ubatch / (double) MiB, params.n_ubatch, budget / (double) MiB);
                }
            }
        }
    }

    // --- host prompt-memory budgets -----------------------------------------
    // the server keeps two RAM caches next to the model: the context checkpoints of each slot and
    // the prompt cache. both default to a size picked for a machine with more RAM to spare than a
    // local small-VRAM runner has (the model itself is already pinned in host memory here):
    //   - a checkpoint stores the recurrent state of the model (not the KV of the full-attention
    //     layers), so its size follows the model and not the context: 62.8 MiB for
    //     Qwen3.6-35B-A3B, i.e. the default 32 checkpoints cost 2.0 GiB at any context length.
    //   - the prompt cache can grow to --cache-ram (8 GiB) and every stored prompt brings its own
    //     KV copy plus its checkpoints (a 256K prompt is ~3.5 GiB).
    // price them as a share of the physical RAM so a machine with the model pinned does not end up
    // with ~30 GiB of the caches on top. explicit flags always win; --auto-tune off restores the
    // upstream defaults (32 checkpoints, 8 GiB prompt cache).
    if (host_total > 0) {
        if (params.ctx_checkpoint_mib == 0) {
            params.ctx_checkpoint_mib = (int32_t) std::clamp<size_t>(host_total / (64 * MiB), 256, 2048);
            LOG_INF("%s: context checkpoint budget %d MiB (the oldest are dropped beyond it)\n",
                    __func__, params.ctx_checkpoint_mib);
        }
        if (!params.cache_ram_explicit && params.cache_ram_mib > 0) {
            // the cache is only useful if it can hold at least one full state (the KV of the whole
            // context, its draft state and its own checkpoints); a smaller budget evicts every entry
            const uint64_t kv_mib = autotune_kv_bytes_split(
                    info, params.cache_type_k, params.cache_type_v, n_ctx) * n_streams / MiB;
            const uint64_t one_state_mib = kv_mib + (uint64_t) params.ctx_checkpoint_mib + 256;
            int32_t budget = (int32_t) std::clamp<size_t>(host_total / (16 * MiB), 512, 8192);
            if ((uint64_t) budget < one_state_mib && one_state_mib < 8192) {
                budget = (int32_t) one_state_mib;
            }
            // on a RAM-tight machine (the weights are already mmap'd and a long context moved the
            // KV to host-visible memory) an unbounded prompt cache evicts the model's own page
            // cache on the first save. leave 1 GiB of headroom after weights + host KV.
            if (info.file_bytes > 0) {
                const uint64_t used_mib = info.file_bytes / MiB + kv_mib;
                const uint64_t room = host_total / MiB > used_mib + 1024
                    ? host_total / MiB - used_mib - 1024 : 0;
                if ((uint64_t) budget > room) {
                    budget = room < 256 ? 0 : (int32_t) room;
                    LOG_INF("%s: prompt cache capped to %d MiB by host RAM (weights + host KV "
                            "leave %" PRIu64 " MiB)\n", __func__, budget, room);
                }
            }
            if (budget < params.cache_ram_mib) {
                params.cache_ram_mib = budget;
                LOG_INF("%s: prompt cache %d MiB (host RAM share, one full state = %" PRIu64 " MiB)\n",
                        __func__, budget, one_state_mib);
            }
        }
    }

    // --- load mode ---------------------------------------------------------
    // host experts must be resident: mmap'd expert pages are not pinned and cost ~2x on upload
    // and ~1.5x on decode (docs/baseline.md, benchmark 2). only pin when the host has the room.
    // The device holds its share of the weights, so only the rest has to stay in host RAM: the
    // whole-file test used to fail on any machine at 1M even when the host share fit comfortably.
    if (params.load_mode == LLAMA_LOAD_MODE_AUTO && host_experts) {
        const uint64_t dev_share = std::min<uint64_t>(info.file_bytes, dev_total);
        const uint64_t host_bytes = info.file_bytes - dev_share;
        // room for the host-visible KV cache, the compute buffers and the OS
        const uint64_t need = host_bytes + 6ull * 1024 * MiB;
        if (host_total == 0 || host_total >= need) {
            params.load_mode = LLAMA_LOAD_MODE_NONE;
            LOG_INF("%s: expert weights stay in host memory, loading without mmap (%.0f MiB host)\n",
                    __func__, host_bytes / (double) MiB);
        } else {
            LOG_WRN("%s: not enough host memory to pin %.0f MiB of host weights, keeping mmap\n",
                    __func__, host_bytes / (double) MiB);
        }
    }

    // --- CPU router for the host-expert layers ------------------------------
    // at long context the per-layer GPU->CPU handoff dominates; moving the router with the experts
    // removes one sync point per layer (measured +13% TG at 10k, neutral at short context).
    const char * env_router = getenv("LLAMA_MOE_CPU_ROUTER");
    const bool router_allowed = env_router == nullptr || strcmp(env_router, "0") != 0;
    if (info.n_expert > 0 && ctx_set && params.n_ctx > 8192 && router_allowed) {
        params.auto_tune_router = true;
        LOG_INF("%s: host-expert routers on the CPU\n", __func__);
    }
}

//
// phase 2: the --fit budget
//

void common_autotune_fit_target(common_params & params) {
    if (!params.auto_tune || !params.fit_params) {
        return;
    }
    if (params.model.path.empty() || autotune_has_placement_overrides(params)) {
        return;
    }

    // -fitt is the user's choice
    if (params.fit_params_target_explicit) {
        return;
    }

    // the fit's default margin is 1 GiB. that leaves 1-2 expert layers unused on an 8 GiB device:
    // the measured optimum fills the device until the transient buffers of prompt processing no
    // longer fit, and the runtime's own guard for the draft head copy (total - used >=
    // max(compute, 768 MiB) + copy) still stops a configuration that would spill.
    // the margin is a placement granularity knob: an expert layer is ~470 MiB, so going from 1 GiB
    // to 192 MiB gives the fit room for the next whole layer at 4K/256K (measured: 4096 TG 39.2 ->
    // 43.3, 262144 TG 34.9 -> 36.4). margins below ~128 MiB start to place layers into the
    // driver's own reservation, which on WDDM is where the paging cliff is.
    // --auto-tune also disables the fit's partial boundary layers: a partial layer splits its MoE
    // across GPU and CPU and collapsed at long context (16K 24.4 vs 39.6 t/s, 256K 22.5 vs 36.4).
    const size_t margin       = 192 * MiB;
    const size_t base_margin  = 1024 * MiB;
    for (size_t i = 0; i < params.fit_params_target.size(); ++i) {
        const size_t cur = params.fit_params_target[i];
        if (cur < base_margin) {
            // already replaced by a previous pass of this function (e.g. the server reloads the
            // model after sleeping); keep the value, it includes whatever was added to it
            continue;
        }
        // keep additions that other components made on top of the default. the mmproj is not
        // charged here: it is passed to the fit as extra per-device memory and added after this
        // replacement, so it is reserved on the device that owns it.
        params.fit_params_target[i] = margin + (cur - base_margin);
    }
    LOG_INF("%s: --fit margin %zu MiB (whole layers, fills the device like the measured optimum)\n",
            __func__, margin / MiB);
}

//
// phase 3: routers of the host-expert layers
//

void common_autotune_fit_post(common_params & params) {
    if (!params.auto_tune || !params.auto_tune_router) {
        return;
    }

    auto & overrides = params.tensor_buft_overrides;
    if (overrides.empty()) {
        return;
    }

    // the fit wrote the expert overrides of the partial (host-expert) layers into the front of the
    // padded array. layers that are not partial at all already live entirely on the CPU, router
    // included. add a router override for every layer whose experts overflowed.
    std::vector<int> host_layers;
    size_t n_used = 0;
    for (; n_used < overrides.size(); ++n_used) {
        const auto & o = overrides[n_used];
        if (o.pattern == nullptr) {
            break;
        }
        if (o.buft != ggml_backend_cpu_buffer_type()) {
            continue;
        }
        int layer = -1;
        if (sscanf(o.pattern, "blk\\.%d\\.", &layer) == 1 && layer >= 0) {
            if (std::find(host_layers.begin(), host_layers.end(), layer) == host_layers.end()) {
                host_layers.push_back(layer);
            }
        }
    }
    if (host_layers.empty()) {
        return;
    }
    if (n_used + host_layers.size() + 1 >= overrides.size()) {
        LOG_WRN("%s: not enough room for the router overrides\n", __func__);
        return;
    }

    // keep the pattern strings alive for the lifetime of the process
    static std::deque<std::string> patterns;
    size_t i = n_used;
    for (int layer : host_layers) {
        patterns.push_back(llm_ffn_block_regex(layer, LLM_FFN_ROUTER_REGEX));
        overrides[i].pattern = patterns.back().c_str();
        overrides[i].buft    = ggml_backend_cpu_buffer_type();
        ++i;
    }
    overrides[i].pattern = nullptr;
    overrides[i].buft    = nullptr;

    LOG_INF("%s: %zu host-expert layers run their router on the CPU\n", __func__, host_layers.size());
}

//
// phase 4: runtime context parameters that do not change the placement
//

void common_autotune_fit_post_ctx(common_params & params, llama_context_params & cparams) {
    if (!params.auto_tune || !params.auto_tune_batch) {
        return;
    }
    if (!autotune_has_vision(params) || !params.auto_tune_host_experts) {
        return;
    }

    // The fit placed the layers with the 2048-token prompt batch, which is the measured optimum
    // for text. An image prompt adds the projector work on top of the same device, and at long
    // context the 2048-token text compute buffer no longer fits beside the placed layers even
    // with a larger fit margin (measured at 256K: `vk::Queue::submit: ErrorOutOfDeviceMemory`
    // for every fit margin from 512 to 1024 MiB). The placement is still the text-optimal one,
    // so keep it and create the context with a smaller batch: 1024 succeeds at 256K while 1536
    // still fails; below 32K the 2048 batch fits and is kept.
    // one slot leaves enough device memory for the 2048-token image prefill at 256K; the cap
    // is only needed when the user keeps multiple slots.
    const uint32_t cap = 1024;
    if (cparams.n_ctx > 32768 && cparams.n_seq_max > 1 && cparams.n_ubatch > cap) {
        LOG_INF("%s: vision at ctx %u, ubatch %u -> %u for the image prefill\n",
                __func__, cparams.n_ctx, cparams.n_ubatch, cap);
        cparams.n_ubatch = cap;
    }
}

#pragma once

// Automatic performance tuning: with only the model and the context size given, derive the
// parameters that are otherwise found by hand on the reference machine:
//   - KV cache types      (quality as high as the context/hardware budget allows)
//   - MTP speculative decoding and its draft depth (models that ship a NextN head)
//   - draft-only low-precision output head (when the placement leaves room for it)
//   - prompt batch sizes  (context dependent)
//   - pinned (non-mmap) loading when the experts stay in host memory
//   - how far the layer placement may fill the device (the --fit budget)
//   - CPU routing of the host-expert MoE layers at long context
//   - one server slot on host-expert models (the default four compete for device memory)
//   - whether a multimodal projector runs on the CPU or the GPU
//   - the runtime ubatch when vision shares a multi-slot server with the placed layers
//
// the measured relationships behind these rules are in docs/auto-tune.md.

#include "ggml.h"
#include "llama.h"

#include <cstdint>
#include <string>
#include <vector>

struct common_params;

enum llama_example;

// facts about the model that the tuner reads from the GGUF metadata and tensor table
struct common_autotune_model_info {
    bool ok = false;

    std::string arch;
    int32_t n_block   = 0; // block_count (transformer + NextN blocks)
    int32_t n_nextn   = 0; // nextn_predict_layers
    int32_t n_layer   = 0; // trunk blocks (n_block - n_nextn)
    int32_t n_expert  = 0;
    int32_t n_expert_used = 0; // experts active per token
    uint32_t n_ctx_train = 0;

    // inkling2: the relative-position bias is gathered into [n_head, n_kv, n_tokens] f32
    // per full-attention layer, so the graph grows with the context and the ubatch
    uint32_t n_head_max = 0;  // largest attention head count over the blocks
    uint32_t n_relative = 0;  // relative bias length (0 = no such bias)

    uint64_t file_bytes = 0;

    uint64_t expert_bytes = 0; // all sparse expert tensors (trunk + MTP)
    uint64_t dense_bytes  = 0; // everything else that is loaded (excluding the output head)

    // average and maximum routed-expert bytes of one trunk layer; the placement moves whole
    // layers, so these convert a draft's memory footprint into displaced layers
    uint64_t expert_layer_bytes     = 0;
    uint64_t expert_layer_bytes_max = 0;

    // per-token KV elements (K + V, summed over the attention blocks), 0 if the layout is unknown.
    // the split counts let the tuner spend the budget on K (the quality-sensitive half) and keep
    // V at a lower precision; they fall back to half of kv_tok_elems when the layout is unknown.
    uint64_t kv_tok_elems = 0;
    uint64_t kv_k_tok_elems = 0;
    uint64_t kv_v_tok_elems = 0;

    // the MTP blocks: their KV cache and their weights. MTP off skips the weights (load_mtp),
    // so the draft footprint is KV + compute reserve + head copy + these tensors
    uint64_t mtp_tok_elems         = 0; // K + V elements per token in the MTP blocks
    uint64_t mtp_indexer_tok_elems = 0; // indexer cache elements per token (raw | pooled)
    uint64_t mtp_bytes             = 0; // all tensors of the MTP blocks

    // block-sparse indexer (QSA/DSA): the per-row scan is O(n_ctx / kpool) and speculative
    // decoding cannot amortize it, so it enters the MTP break-even
    uint32_t indexer_layers    = 0; // trunk layers with an indexer key projection
    uint32_t indexer_head_size = 0; // indexer key length
    uint32_t indexer_n_head    = 0; // indexer query heads
    uint32_t indexer_top_k     = 0; // cells the indexer keeps per row (selection width)
    uint32_t indexer_kpool     = 0; // smallest compress ratio above 1, 0 if not pooled

    // the target output head: the source of the draft-only low-precision copy
    ggml_type output_type = GGML_TYPE_COUNT;
    uint64_t  output_elems = 0;

    bool has_mtp() const { return n_nextn > 0; }
};

bool common_autotune_read_model_info(const std::vector<std::string> & paths, common_autotune_model_info & info);

// phase 1: runs after argument parsing, needs no model load. sets the parameters that must be
// known before the context is created (KV types, speculative decoding, batches, load mode).
void common_autotune_apply(common_params & params, llama_example ex);

// phase 2: adjusts the --fit margin to the measured optimum and disables partial boundary layers.
// called by common_fit_apply before the placement is computed.
void common_autotune_fit_target(common_params & params);

// phase 3: after --fit placed the layers, move the routers of the host-expert layers to the CPU.
void common_autotune_fit_post(common_params & params);

// phase 4: after --fit, adjust the runtime context parameters that do not change the placement.
// the fit measures with the larger batch; the context may then be created with a smaller ubatch
// when vision needs the transient compute buffers to fit beside the placed layers.
void common_autotune_fit_post_ctx(common_params & params, llama_context_params & cparams);

// bytes of a draft-only low-precision copy of the output head, 0 if it may not be used
uint64_t common_autotune_draft_head_bytes(const common_autotune_model_info & info, ggml_type type);

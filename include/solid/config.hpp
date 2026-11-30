// 模型、推理和 attention 配置字段，以及读取配置的入口。
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace solid {

struct ModelFile {
    std::filesystem::path path;
    std::string sha256;
};

struct AttentionConfig {
    bool enabled = false;
    bool in_memory = false;
    bool sparse = false;
    bool infllm_attention = false;
    bool gpu_decode = true;
    bool interleaved = false;
    bool fuse_kv_projection = false;
    bool prefetch = false;
    bool prefetch_ahead = true;
    bool coalesce_uploads = true;
    bool per_completion_uploads = false;
    bool prefetch_trace = false;
    std::string schedule = "naive";
    bool schedule_trace = false;
    bool selection_trace = true;
    std::string selection_backend = "auto";
    std::string prefill_backend = "auto";
    std::uint32_t prefill_tile_tokens = 512;
    std::uint32_t prefetch_queue_depth = 64;
    int io_cpu=-1,coordinator_cpu=-1;
    std::uint32_t prefetch_slots_per_head = 0;
    std::uint32_t block_tokens = 32;
    std::uint32_t context_budget_tokens = 0;
    std::uint32_t init_tokens = 0;
    std::uint32_t local_tokens = 0;
    std::uint32_t representative_count = 1;
    std::uint32_t write_buffer_bytes_per_layer = 32768;
    std::filesystem::path session_file;
    std::filesystem::path selection_replay;
    bool keep_session_file = false;
    // 复用上轮文件已分配的空间；每次推理仍从空的逻辑 KV 开始。
    bool reuse_session_file = false;
    // SSD 文件每层/每头的预留容量；0 跟随逻辑上下文，诊断时可固定文件偏移。
    std::uint32_t session_file_capacity_tokens = 0;
    bool direct_decode_reads = false;
};

struct RunConfig {
    std::filesystem::path model;
    std::string model_sha256;
    std::vector<ModelFile> additional_model_files;
    std::filesystem::path prompt;
    std::filesystem::path output;
    std::uint32_t context_tokens = 4096;
    std::uint32_t batch_tokens = 512;
    std::uint32_t microbatch_tokens = 128;
    std::uint32_t max_new_tokens = 512;
    int threads = 4;
    int gpu_layers = 99;
    bool flash_attention = true;
    bool kv_on_gpu = true;
    bool ignore_eos = false;
    std::string kv_dtype = "f16";
    std::string kv_projection_weight_dtype;
    std::vector<std::int32_t> prompt_token_ids;
    AttentionConfig attention;
    bool dump_logits = false;
    bool replay = false;
    std::vector<std::int32_t> replay_token_ids;

    static RunConfig load(const std::filesystem::path & path);
};

} // namespace solid

// 稀疏上下文预算、代表向量索引和选块入口；同时提供 CPU attention 参考计算。
#pragma once

#include "solid/kv_store.hpp"
#include "solid/block_ranker.hpp"
#include <deque>
#include <vector>

namespace solid {

// total 包含 init、local 和选中历史；Prefill 分组还受近期窗口长度约束。
struct SparseBudget {
    std::uint32_t total = 1024;
    std::uint32_t initial = 32;
    std::uint32_t local = 480;
    std::uint32_t representatives = 1;
    bool shared_heads = false;
    bool infllm_attention = false;
    void validate(const KvGeometry & geometry) const;
    // 返回 min(512, local)，即一次检索覆盖的 Prefill token 数上限。
    std::uint32_t prefill_group_tokens() const;
    std::uint32_t cache_slots(const KvGeometry & geometry) const;
    std::uint64_t complete_history_blocks(const KvGeometry & geometry, std::uint64_t position) const;
    std::uint64_t recent_start(const KvGeometry & geometry, std::uint64_t position) const;
};
struct RelativeRope {
    std::uint32_t dimensions;
    float base;
    bool split_halves;
    void rotate(float * row, std::uint32_t position) const;
};
// InfLLM retrieval averages global Q in its compute dtype (llama.cpp F32).
// The caller owns width output elements; KV storage precision is independent.
void mean_infllm_query(const float * queries, float * mean, std::size_t width, std::uint32_t count);

// 维护各层历史块代表；正式 CUDA 路径把代表和待定 Key 留在设备上。
class RepresentativeIndex {
public:
    RepresentativeIndex(KvGeometry geometry, std::uint32_t query_heads, SparseBudget budget);
    void observe(std::uint32_t layer, std::uint64_t position, const std::vector<float> & query,
                 const std::vector<Half> & keys);
    void observe_query(std::uint32_t layer, std::uint64_t position, const std::vector<float> & query);
    void begin_probability_query(std::uint32_t layer, std::uint64_t position);
    void observe_prefill_scores(std::uint32_t layer, std::uint64_t first, std::uint32_t count,
                                const std::vector<Half> & kv, const std::vector<float> & key_scores);
    bool device_probabilities() const { return device_probabilities_; }
    DeviceKeyWindow probability_key_window(std::uint32_t layer) const {
        return ranker_ && device_probabilities_ ? ranker_->probability_key_window(layer) : DeviceKeyWindow{};
    }
    // 用近期 attention 的真实概率更新待定 Key 分数，完整块退出窗口后生成代表。
    void observe_device_probabilities(std::uint32_t layer, std::uint64_t first, std::uint32_t count,
                                     DeviceKvBatch kv, DeviceQuery scores, bool key_major, void * compute_stream = nullptr,
                                     bool on_compute = false);
    void finish_device_probabilities();
    void observe_prefill_device_scores(std::uint32_t layer, std::uint64_t first, std::uint32_t count,
        DeviceKvBatch kv, DeviceQuery scores);
    void append_keys(std::uint32_t layer, std::uint64_t position, const std::vector<Half> & keys);
    void observe_probabilities(std::uint32_t layer, std::uint64_t position, const std::vector<float> & probabilities);
    void observe_query_device(std::uint32_t layer, std::uint64_t position, DeviceQuery query,bool will_rank=false);
    void finish_query_for_rank_device();
    // 追加设备上的原始 Key，供后续近期窗口和代表构造使用。
    void append_keys_device(std::uint32_t layer, std::uint64_t position, DeviceKeys keys,void * compute_stream=nullptr);
    void observe_batch_device(std::uint32_t layer,std::uint64_t first,std::uint32_t tokens,DeviceQuery query,DeviceKvBatch kv);
    std::optional<DeviceMemory> direct_memory() const { return ranker_ && ranker_->builder_window() ? ranker_->direct_memory() : std::optional<DeviceMemory>{}; }
    std::optional<DeviceMemory> rank_memory() const { return ranker_ ? ranker_->direct_memory() : std::optional<DeviceMemory>{}; }
    bool ready(std::uint32_t layer, std::uint64_t block) const;
    std::uint64_t complete_blocks(std::uint32_t layer) const { return complete_blocks_.at(layer); }
    // A pending probability receipt may already describe fully mature blocks.
    // Ranking waits for that receipt on its own stream before reading them.
    std::uint64_t rankable_blocks(std::uint32_t layer) const {
        const auto complete=complete_blocks_.at(layer);
        return pending_probability_ && pending_probability_->layer==layer
            ? std::max(complete,pending_probability_->block_end) : complete;
    }
    double score(std::uint32_t layer, std::uint32_t head, std::uint64_t block, const std::vector<float> & query) const;
    std::vector<std::uint64_t> representative_positions(std::uint32_t layer, std::uint32_t head, std::uint64_t block) const;
    std::uint64_t resident_bytes() const;
    std::uint32_t query_heads() const { return query_heads_; }
    const KvGeometry & representative_geometry() const { return geometry_; }
    std::uint64_t history_start() const { return budget_.shared_heads ? budget_.initial : 0; }
    void set_ranker(std::unique_ptr<BlockRanker> ranker);
    RankerStats ranker_stats() const { return ranker_ ? ranker_->stats() : RankerStats{}; }
    const char * ranker_name() const { return ranker_ ? ranker_->name() : "cpu"; }
    const char * builder_name() const { return ranker_ ? ranker_->builder_name() : "cpu"; }
    std::vector<std::vector<std::uint64_t>> rank_blocks(std::uint32_t layer, const std::vector<float> & query,
                                                       const BlockCandidates & candidates) const;
    std::vector<std::vector<std::uint64_t>> rank_blocks(std::uint32_t layer, DeviceQuery query,
                                                       const BlockCandidates & candidates) const;
    std::vector<std::vector<std::uint64_t>> rank_blocks(std::uint32_t layer, DeviceQueryWithEvent query,
                                                       const BlockCandidates & candidates) const;
    RankCompletion submit_rank_blocks(std::uint32_t layer, DeviceQuery query, const BlockCandidates & candidates) const;
private:
    struct Representative { std::uint64_t position; double score; std::vector<Half> key; };
    struct Block { std::uint32_t finalized = 0; std::vector<Representative> tokens; };
    struct Pending { std::uint64_t position; std::vector<Half> keys; std::vector<double> scores; };
    KvGeometry geometry_;
    std::uint32_t query_heads_;
    std::uint32_t kv_heads_;
    SparseBudget budget_;
    std::vector<std::deque<Pending>> pending_;
    std::vector<std::vector<Block>> blocks_;
    std::vector<std::uint64_t> lengths_;
    std::vector<std::uint64_t> complete_blocks_;
    std::vector<bool> query_pending_;
    std::vector<std::uint64_t> probability_lengths_;
    std::unique_ptr<BlockRanker> ranker_;
    bool device_probabilities_ = false;
    bool device_only_representatives_ = false;
    struct ProbabilityReceipt { std::uint32_t layer; std::uint64_t end, block_end; };
    std::optional<ProbabilityReceipt> pending_probability_;
    void accept_probability_blocks(std::uint32_t layer, const std::vector<BuiltRepresentatives> & built);
    void publish(BlockRanker & ranker, std::uint32_t layer, std::uint64_t first, std::uint64_t count) const;
    RepresentativeSeed builder_seed(std::uint32_t layer) const;
    void accept_built(std::uint32_t layer, std::uint64_t position, const std::optional<BuiltRepresentatives> & built);
    void release_published_keys(std::uint32_t layer, std::uint64_t block);
    void finalize_before(std::uint32_t layer, std::uint64_t first, double divisor);
    std::size_t index(std::uint32_t layer, std::uint32_t head) const;
    Block & host_block(std::uint32_t layer, std::uint32_t head, std::uint64_t block);
    double infllm_shared_score(std::uint32_t layer, std::uint64_t block, const std::vector<float> & query) const;
    std::vector<std::vector<std::uint64_t>> rank_impl(std::uint32_t layer, const std::vector<float> * query,
                                                     const DeviceQuery * device, const BlockCandidates & candidates,
                                                     void * cuda_ready_event = nullptr, RankCompletion * completion = nullptr) const;
};

struct HeadSelection {
    std::vector<std::uint64_t> positions;
    std::vector<std::uint64_t> blocks;
};
using SelectionCompletion = std::function<std::vector<HeadSelection>()>;
// 异步提交正式选块；调用返回的收取函数时获得各 head 的最终位置和块编号。
SelectionCompletion submit_select_blocks(const KvGeometry & geometry, const SparseBudget & budget,
    const RepresentativeIndex & representatives, std::uint32_t layer, std::uint64_t position, DeviceQuery query);

std::vector<HeadSelection> select_blocks(const KvGeometry & geometry, const SparseBudget & budget,
                                        const RepresentativeIndex & representatives, std::uint32_t layer,
                                        std::uint64_t position, const std::vector<float> & query);
std::vector<HeadSelection> select_blocks(const KvGeometry & geometry, const SparseBudget & budget,
                                        const RepresentativeIndex & representatives, std::uint32_t layer,
                                        std::uint64_t position, DeviceQuery query);
inline constexpr std::uint32_t infllm_prefill_chunk_tokens = 512;
struct PrefillContext {
    std::vector<std::uint64_t> positions;
    std::size_t local_only_from;
};
// 为一组 Prefill token 选择历史上下文，并记录局部分支专用位置的边界。
PrefillContext select_prefill_context(const KvGeometry & geometry, const SparseBudget & budget,
    const RepresentativeIndex & representatives, std::uint32_t layer, std::uint64_t first, std::uint32_t count,
    const std::vector<float> & mean_query);
PrefillContext select_prefill_context(const KvGeometry & geometry, const SparseBudget & budget,
    const RepresentativeIndex & representatives, std::uint32_t layer, std::uint64_t first, std::uint32_t count,
    DeviceQuery mean_query);
PrefillContext select_prefill_context(const KvGeometry & geometry, const SparseBudget & budget,
    const RepresentativeIndex & representatives, std::uint32_t layer, std::uint64_t first, std::uint32_t count,
    DeviceQueryWithEvent mean_query);

// Q contains query-head-major vectors. K/V retain absolute positions and FP16 precision.
// CPU 参考：分块读取选定 KV，用在线 softmax 累积 attention 输出。
std::vector<float> streamed_attention(KvStore & store, std::uint32_t layer, std::uint64_t position,
                                      std::uint32_t query_heads, const std::vector<float> & query, float scale,
                                      const std::vector<HeadSelection> * selected = nullptr, const RelativeRope * rope = nullptr,
                                      std::uint32_t local = 0, std::vector<float> * probabilities = nullptr);
} // namespace solid

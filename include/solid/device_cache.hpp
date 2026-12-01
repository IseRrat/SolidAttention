// 显存 KV 槽位和传输接口；跟踪上传回执及 attention 对槽位的占用。
#pragma once
#include "solid/prefetch.hpp"
#include <set>

namespace solid {
struct CurrentDeviceKv {
    std::uint32_t layer=0;
    std::uint64_t position=0;
    DeviceKvBatch kv;
    bool unarchived = false;
};
struct CurrentBlock {
    std::uint32_t layer=0;
    std::uint64_t position=0;
};
struct DeviceUpload {
    std::uint32_t slot;
    const KvBlock * block;
};
// 实际搬运的后端接口；返回的 ticket 表示数据何时可安全使用或覆盖。
class DeviceTransport {
public:
    virtual ~DeviceTransport() = default;
    // Upload must preserve the source until completion. An exception must drain
    // any copy started by this call before returning control to the caller.
    virtual std::uint64_t upload(std::uint32_t slot, const KvBlock & block) = 0;
    virtual bool batches_uploads() const { return false; }
    virtual bool coalesces_uploads() const { return true; }
    virtual bool fixed_upload_groups() const { return true; }
    // All source blocks remain borrowed until the shared ticket completes.
    virtual std::uint64_t upload_batch(const std::vector<DeviceUpload> &) {
        throw std::logic_error("batched device KV transfer is disabled");
    }
    virtual std::optional<DeviceMemory> current_memory() const { return {}; }
    // Retain prefix rows [0,prefix), upload the missing historical rows, and
    // copy the current device row. The borrowed device source stays live until
    // the ticket completes; exceptions drain any started writers/readers.
    virtual std::uint64_t upload_current(std::uint32_t,const KvBlock *,const CurrentDeviceKv &,std::uint32_t) {
        throw std::logic_error("current device KV transfer is disabled");
    }
    virtual bool complete(std::uint64_t ticket, bool wait) = 0;
    // Wait for issued copies; ticket receipts remain valid for complete().
    virtual void drain() = 0;
    virtual void wait_batch() { drain(); }
    virtual std::uint64_t resident_bytes() const = 0;
    virtual bool shared_memory() const { return false; }
    virtual bool aliases_host_slots() const { return false; }
    virtual bool binds_host_slots() const { return aliases_host_slots(); }
    virtual bool defer_prefetch_slots() const { return aliases_host_slots(); }
    virtual Half * host_slot_storage(std::uint32_t) const { return nullptr; }
    virtual std::shared_ptr<void> host_storage_owner() const { return {}; }
};
struct DeviceCacheStats {
    std::uint64_t uploads = 0;
    std::uint64_t upload_bytes = 0;
    std::uint64_t reused_blocks = 0;
    std::uint64_t overwritten_blocks = 0;
    std::uint64_t stale_events = 0;
    std::uint64_t resident_bytes = 0;
    std::uint64_t staging_bytes = 0;
    std::uint64_t shared_resident_bytes = 0, shared_host_copy_bytes = 0;
    std::uint64_t current_device_rows=0,current_device_bytes=0,current_host_bytes=0;
    std::uint64_t refreshed_tails=0,retained_prefix_bytes=0;
};
class DeviceCache {
public:
    DeviceCache(Prefetcher & host, KvGeometry geometry, std::uint32_t query_heads, DeviceTransport & transport,
                const std::filesystem::path & trace = {});
    ~DeviceCache();
    // before_upload runs immediately before a new transfer starts, not after its
    // enqueue returns; the graph boundary may arrive during that enqueue.
    // 把预测阶段已经读好的块送往显卡；individual 控制逐块提交。
    void prefetch_ready(const std::function<void()> & before_upload = {},bool individual=false);
    // 边收预测读盘回执边推进上传；完整预测集合读完、上传完后才返回。
    void finish_prefetch(bool individual=false);
    // 正式选块接管上传：停止后续预测上传，保留已经提交的 H2D 及其源缓冲。
    void handoff_prefetch();
    void reap_transfers();
    void wait_transfers();
    void wait_history_ready();
    void stage(const std::vector<SlotLease> & host_leases);
    void begin_stage(const std::vector<BlockIdentity> & identities,std::optional<CurrentBlock> current = {});
    void stage_ready(const SlotLease & host_lease,const std::shared_ptr<BlockStage> & stage = {},
                     const std::function<void()> & before_upload = {});
    // The caller has prepared this layer bank. Keep source leases until the
    // normal queue-boundary reap; do not scan all pending tickets per CQE.
    void stage_ready_completion(const SlotLease & lease,const std::shared_ptr<BlockStage> & stage = {},
                                const std::function<void()> & before_upload = {});
    // 提交同批已读好的正式选块，允许传输后端合并连续范围。
    void stage_ready_batch(const std::vector<SlotLease> & leases,const std::shared_ptr<BlockStage> & stage,
                           const std::function<void()> & before_upload = {});
    // 安装选中 KV 并返回 attention 掩码；同时占用本次计算需要的槽位。
    // CUDA 紧凑路径改填 compact_plan，返回空掩码。每头依次为 budget 个物理行号、
    // 有效近期数、有效历史数；缺失位置由设备 mask 屏蔽，填充行不参与计算。
    std::vector<Half> prepare(const std::vector<SlotLease> & host_leases, const std::vector<HeadSelection> & selection,
                              bool deferred_upload = false,const CurrentDeviceKv * current = nullptr,
                              bool keep_history_in_flight = false,std::uint32_t local_window = 0,
                              std::vector<std::int32_t> * compact_plan = nullptr,std::uint32_t compact_budget = 0);
    // Called only after the backend confirms attention completion. When the
    // compute stream already waited on the upload events, their tickets may be
    // acknowledged before the host retires the transfer records.
    bool attention_complete(std::uint64_t epoch,bool uploads_acknowledged=false);
    std::uint64_t attention_epoch() const { return epoch_; }
    std::vector<std::uint32_t> current_slots(CurrentBlock current) const;
    bool attention_pending() const { return !attention_.empty(); }
    std::uint32_t tokens_per_head() const;
    void finish();
    DeviceCacheStats stats() const;
    std::optional<SlotLease> find(const BlockIdentity & id) const { return slots_.find(id); }
private:
    // 完整块清单先确定槽位与分组；回执只更新就绪状态，不改变组边界。
    struct UploadMember {
        BlockIdentity identity;
        std::uint32_t slot,host_slot,group;
        std::optional<SlotLease> ready;
        bool resident=false,received=false;
    };
    struct UploadGroup {
        std::uint32_t first,count,remaining;
        bool submitted=false;
        std::shared_ptr<BlockStage> stage;
    };
    // 预测上传独立于正式 Load 规划：pending 只包含尚未提交 H2D 的预测块。
    struct PrefetchUploadBatch {
        std::uint32_t layer;
        std::uint64_t position;
        std::set<BlockIdentity> identities;
        std::set<BlockIdentity> pending;
        std::shared_ptr<trace::Batch> phase;
        bool retained=false;
    };
    std::optional<PrefetchUploadBatch> prefetch_upload_;
    std::uint32_t prefetch_done_layer_ = UINT32_MAX;
    std::uint64_t prefetch_done_position_ = UINT64_MAX;
    PrefetchUploadBatch * prefetch_upload_batch();
    bool prefetch_upload_pending(const BlockIdentity & identity) const;
    bool submit_prefetch_uploads(const std::vector<SlotLease> & leases,const std::shared_ptr<BlockStage> & stage,
                                 const std::function<void()> & before_upload,bool individual=false);
    std::vector<UploadMember> upload_members_;
    std::vector<std::uint32_t> upload_order_;
    std::vector<UploadGroup> upload_groups_;
    std::vector<std::uint32_t> ready_upload_groups_;
    std::size_t ready_upload_first_=0;
    std::uint32_t upload_plan_layer_=UINT32_MAX;
    std::uint64_t upload_plan_position_=UINT64_MAX;
    bool upload_plan_formal_=false;
    bool upload_layout_ready_=false;
    void plan_uploads(std::vector<BlockIdentity> identities,bool formal,bool reuse=false);
    bool prepare_upload_layout();
    const UploadMember * upload_member(const BlockIdentity & identity) const;
    void submit_upload_batch(const std::vector<SlotLease> & leases,const std::shared_ptr<BlockStage> & stage,
                             const std::function<void()> & before_upload = {},const PrefetchUploadBatch * prefetch=nullptr);
    struct TransferSlot {
        std::optional<SlotLease> host;
        SlotLease device;
        std::shared_ptr<BlockStage> stage = {};
    };
    struct Transfer { std::uint64_t ticket; std::vector<TransferSlot> slots; std::shared_ptr<BlockStage> stage; std::shared_ptr<trace::Batch> phase = {}; };
    std::weak_ptr<trace::Batch> upload_phase_;
    std::uint32_t upload_layer_ = UINT32_MAX;
    bool upload_prefetch_ = false;
    std::shared_ptr<trace::Batch> upload_phase(std::uint32_t layer, bool prefetch);
    Prefetcher & host_;
    KvGeometry geometry_;
    std::uint32_t query_heads_;
    DeviceTransport & transport_;
    SlotTable slots_;
    std::vector<Transfer> transfers_;
    std::vector<SlotLease> attention_;
    std::vector<SlotLease> attention_hosts_;
    std::ofstream trace_;
    DeviceCacheStats stats_;
    std::uint64_t epoch_ = 0;
    void poll_transfers(bool wait,std::optional<std::uint64_t> through = {});
    void retain(const std::vector<BlockIdentity> & identities);
    void retain(const std::set<BlockIdentity> & identities);
    SlotLease upload(const SlotLease & host,const std::shared_ptr<BlockStage> & stage = {},
                     const std::function<void()> & before_upload = {});
    void upload_batch(const std::vector<SlotLease> & leases,const std::shared_ptr<BlockStage> & stage,
                      const std::function<void()> & before_upload = {});
    SlotLease upload_current(const BlockIdentity & identity,const std::optional<SlotLease> & host,const CurrentDeviceKv & current);
    std::optional<SlotLease> acquire_shared(const BlockIdentity & identity,std::uint32_t slot);
    std::optional<SlotLease> prefix(const BlockIdentity & identity) const;
    void event(const char * name, const SlotLease & lease,const CurrentDeviceKv * current=nullptr,
               std::uint32_t retained=0,std::uint64_t source_generation=0);
};
} // namespace solid

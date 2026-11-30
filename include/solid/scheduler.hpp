// 层级任务 DAG、关键路径/LST 优先级、工作线程及可选调度记录。
#pragma once
#include <condition_variable>
#include <unordered_map>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <optional>
#include "solid/trace.hpp"

namespace solid {
enum class ScheduleMode { naive, overlap, sync_reuse };
ScheduleMode parse_schedule_mode(const std::string & name);
const char * schedule_mode_name(ScheduleMode mode);

enum class TaskResource { host, ssd, h2d, d2h, gpu };
enum class TaskState { pending, running, complete, failed };
struct TaskSpec {
    std::string name;
    TaskResource resource = TaskResource::host;
    std::vector<std::uint32_t> predecessors;
    // 静态排序单位；推理路径各微任务固定为 1，运行中保持不变。
    std::uint64_t cost_units = 1;
};
struct TaskRecord {
    TaskSpec spec;
    TaskState state = TaskState::pending;
    std::uint64_t start_ns = 0, end_ns = 0, latest_start = 0;
    bool critical = false;
    std::optional<std::uint64_t> device_ns{};
    std::uint64_t duration_ns() const { return device_ns.value_or(end_ns-start_ns); }
};
// Scheduling queries do not need to copy the name or predecessor storage.
struct TaskSnapshot {
    TaskState state;
    std::uint64_t start_ns, end_ns, latest_start;
    bool critical;
    std::optional<std::uint64_t> device_ns;
    std::uint64_t duration_ns() const { return device_ns.value_or(end_ns-start_ns); }
};
class ScheduleTrace {
public:
    explicit ScheduleTrace(const std::filesystem::path & path = {});
    ~ScheduleTrace();
    std::uint64_t now() const;
    bool enabled() const { return stream_.is_open(); }
    void define(std::uint64_t frame, std::uint32_t layer, std::uint64_t position, ScheduleMode mode,
                std::uint32_t task, const TaskSpec & spec);
    void event(std::uint64_t frame, std::uint32_t task, const char * name, std::uint64_t timestamp,
               const std::string & fence = {},std::optional<std::uint64_t> device_ns = {});
    void flush();
private:
    std::uint64_t origin_;
    std::mutex mutex_;
    std::ofstream stream_;
};
// 层级微任务依赖图；任务只有在前驱完成后才进入就绪集合。
class TaskDag {
public:
    TaskDag(std::vector<TaskSpec> tasks, ScheduleTrace * trace = nullptr, std::uint64_t frame = 0,
            std::uint32_t layer = 0, std::uint64_t position = 0, ScheduleMode mode = ScheduleMode::naive,
            bool release_completed = false);
    // 按论文算法 1 排序：关键路径任务优先，其次 I/O，再按最晚开始时间选择。
    std::vector<std::uint32_t> ready(const std::vector<std::uint32_t> & candidates = {}) const;
    // 连续解码图按帧批量追加任务；frame/layer/position 仅用于轨迹，不影响任务身份。
    std::uint32_t append(TaskSpec spec,std::uint64_t frame=0,std::uint32_t layer=0,std::uint64_t position=0);
    std::vector<std::uint32_t> append_many(std::vector<TaskSpec> specs,std::uint64_t frame=0,
                                           std::uint32_t layer=0,std::uint64_t position=0);
    void add_predecessor(std::uint32_t task,std::uint32_t before);
    void start(std::uint32_t task, std::uint64_t now,const std::string & proof = {});
    void complete(std::uint32_t task, std::uint64_t now, const std::string & fence = {},std::optional<std::uint64_t> device_ns = {});
    // 可选的推测任务被正式选择放弃时，不启动物理任务，只关闭该节点。
    void skip(std::uint32_t task,std::uint64_t now,const std::string & proof);
    // 用一份实际同步完成证明，同时确认它覆盖的多个任务。
    void fence(const std::vector<std::uint32_t> & covered, std::uint64_t now, const std::string & proof);
    void abort(std::uint64_t now);
    bool finished() const;
    TaskRecord task(std::uint32_t id) const;
    TaskSnapshot snapshot(std::uint32_t id) const;
    // 连续图回收后仍使用递增编号；size 仅表示当前保留的节点数。
    std::uint32_t next_id() const { return next_id_; }
    bool has_task(std::uint32_t id) const;
    std::size_t size() const { return nodes_.size(); }
private:
    struct Origin { std::uint64_t frame; std::uint32_t layer; std::uint64_t position; };
    struct Node {
        TaskRecord task;
        Origin origin;
        // 执行入度在前驱完成时递减；排序工作字段仅用于当前图的拓扑遍历。
        std::uint32_t remaining=0;
        mutable std::uint32_t topo_remaining=0;
        mutable std::uint64_t earliest=0,tail=0;
        std::vector<std::uint32_t> successors;
        trace::Range range;
    };
    std::unordered_map<std::uint32_t,Node> nodes_;
    std::uint32_t next_id_=0;
    bool release_completed_=false;
    // 构图校验与当前图排序复用工作区；连续图的容量随在途任务数增长。
    struct AppendScratch {
        std::vector<std::uint32_t> indegree, order;
        std::vector<std::vector<std::uint32_t>> successors;
    } append_scratch_;
    mutable std::vector<std::uint32_t> topology_;
    mutable bool priorities_dirty_=true;
    std::size_t completed_=0;
    mutable std::uint64_t makespan_=0;
    ScheduleTrace * trace_;
    ScheduleMode mode_=ScheduleMode::naive;
    mutable std::recursive_mutex mutex_;
    // 节点编号是身份，不是数组下标；已删除的编号不再被使用。
    Node & node(std::uint32_t id) { return nodes_.at(id); }
    const Node & node(std::uint32_t id) const { return nodes_.at(id); }
    void update_priorities() const;
    void release_successors(std::uint32_t id);
};
// One persistent worker, one bounded job. Exceptions are delivered by join().
// 复用一个常驻 CPU 线程执行任务；submit 提交，join 等待并收取异常。
class TaskWorker {
public:
    explicit TaskWorker(int cpu=-1, const char * name="sa.worker");
    ~TaskWorker();
    void submit(std::function<void()> work);
    void join();
    void wait_until(const std::function<bool()> & ready);
    void notify_progress();
private:
    std::mutex mutex_;
    std::condition_variable cv_;
    std::function<void()> work_;
    std::exception_ptr error_;
    bool stopping_ = false, busy_ = false, done_ = false;
    std::thread thread_;
    bool initialized_=false;
    std::exception_ptr initialization_error_;
    void run();
};
struct ScheduleStats {
    bool coalesce_uploads = true;
    bool per_completion_uploads = false;
    std::string completion_backend="graph_boundaries";
    int coordinator_cpu=-1;
    std::uint64_t frames = 0, tasks = 0, worker_jobs = 0;
    std::uint64_t block_frames=0,block_tasks=0;
    // One receipt per semantic frontier. Proof-source counters below explain
    // how Sync 3 was observed; they are not additional synchronization points.
    std::uint64_t selection_receipts = 0, history_ready_receipts = 0, attention_receipts = 0;
    std::uint64_t attention_device_receipts = 0, attention_query_receipts = 0, attention_process_receipts = 0;
    std::uint64_t attention_boundary_receipts = 0, attention_backend_receipts = 0, attention_explicit_receipts = 0;
    std::uint64_t uploads_before_boundary=0,copy_event_queries=0;

    std::uint64_t event_waits = 0, batch_waits = 0, stream_waits = 0;
    std::uint64_t staging_bytes = 0;
    std::uint64_t backend_drains = 0, backend_compute_waits = 0, batch_groups = 0, events_coalesced = 0;
    std::uint64_t historical_upload_batches = 0, historical_upload_blocks = 0, historical_upload_ranges = 0;
    std::uint64_t archive_attention_reuses = 0, archive_separate_completions = 0;
};
} // namespace solid

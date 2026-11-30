// 实现任务依赖推进和关键路径优先选择，并管理持久工作线程与调度统计。
#include "solid/scheduler.hpp"
#include "solid/thread_affinity.hpp"
#include "nlohmann/json.hpp"
#include <algorithm>
#include <chrono>
#include <limits>
#include <stdexcept>

namespace solid {
namespace {
// 取单调时钟的纳秒时间戳，供任务起止计时使用。
std::uint64_t timestamp() { return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
// 把任务使用的资源转成日志名称：CPU、SSD、H2D、D2H 或 GPU。
const char * resource_name(TaskResource resource) {
    switch (resource) {
        case TaskResource::host: return "host";
        case TaskResource::ssd: return "ssd";
        case TaskResource::h2d: return "h2d";
        case TaskResource::d2h: return "d2h";
        case TaskResource::gpu: return "gpu";
    }
    throw std::logic_error("unknown task resource");
}
// 累加两段纳秒时长，并检查总时长是否超过整数可表示范围。
std::uint64_t add(std::uint64_t a, std::uint64_t b) {
    if (b > std::numeric_limits<std::uint64_t>::max() - a) throw std::overflow_error("DAG duration overflow");
    return a + b;
}
}
// 将配置中的模式名称解析为 Naive、计算搬运重叠（OL）或重叠加同步复用（OL+SR）。
ScheduleMode parse_schedule_mode(const std::string & name) {
    if (name == "naive") return ScheduleMode::naive;
    if (name == "overlap") return ScheduleMode::overlap;
    if (name == "overlap+sync_reuse") return ScheduleMode::sync_reuse;
    throw std::invalid_argument("unknown schedule mode");
}
// 把调度模式转回配置名称，供结果和调度日志记录。
const char * schedule_mode_name(ScheduleMode mode) {
    switch (mode) {
        case ScheduleMode::naive: return "naive";
        case ScheduleMode::overlap: return "overlap";
        case ScheduleMode::sync_reuse: return "overlap+sync_reuse";
    }
    throw std::invalid_argument("unknown schedule mode");
}
// 初始化日志时间原点；传入路径时创建逐行 JSON 日志，空路径表示关闭记录。
ScheduleTrace::ScheduleTrace(const std::filesystem::path & path) : origin_(path.empty()?0:timestamp()) {
    if (!path.empty()) {
        if (std::filesystem::exists(path)) throw std::runtime_error("schedule trace already exists");
        stream_.open(path, std::ios::binary);
        if (!stream_) throw std::runtime_error("cannot create schedule trace");
    }
}
// 销毁记录器，由文件流成员自动关闭日志文件。
ScheduleTrace::~ScheduleTrace() = default;
// 详细调度日志开启时读取单调时钟；关闭时返回 0，省去推理中的计时查询。
std::uint64_t ScheduleTrace::now() const { return enabled()?timestamp():0; }
// 写入任务定义：所属层和 token、使用资源、前驱任务及固定排序单位，供离线还原 DAG。
void ScheduleTrace::define(std::uint64_t frame, std::uint32_t layer, std::uint64_t position, ScheduleMode mode,
                           std::uint32_t task, const TaskSpec & spec) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!stream_.is_open()) return;
    stream_ << nlohmann::json({{"event", "define"}, {"frame", frame}, {"layer", layer}, {"position", position},
        {"mode", schedule_mode_name(mode)}, {"task", task}, {"name", spec.name}, {"resource", resource_name(spec.resource)},
        {"predecessors", spec.predecessors}, {"cost_units", spec.cost_units}, {"origin_ns", origin_}, {"clock", "steady_clock_ns"}}).dump() << '\n';
    if (!stream_) throw std::runtime_error("schedule trace write failed");
}
// 写入任务开始、完成或失败事件；可附完成证明和设备实际耗时。
void ScheduleTrace::event(std::uint64_t frame, std::uint32_t task, const char * name, std::uint64_t time, const std::string & fence,std::optional<std::uint64_t> device_ns) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!stream_.is_open()) return;
    nlohmann::json record={{"event", name}, {"frame", frame}, {"task", task}, {"timestamp_ns", time}, {"fence", fence}};
    if (device_ns) record["device_ns"]=*device_ns;
    stream_ << record.dump() << '\n';
    if (!stream_) throw std::runtime_error("schedule trace write failed");
}
// 把日志流中尚未输出的内容交给文件系统，并检查写入状态。
void ScheduleTrace::flush() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stream_.is_open()) { stream_.flush(); if (!stream_) throw std::runtime_error("schedule trace flush failed"); }
}
// 连续图按入度推进并立即删除完成节点；局部层图保留本层状态供完成通知查询。
TaskDag::TaskDag(std::vector<TaskSpec> specs, ScheduleTrace * trace, std::uint64_t frame, std::uint32_t layer,
                 std::uint64_t position, ScheduleMode mode,bool release_completed) :
    release_completed_(release_completed),trace_(trace && trace->enabled()?trace:nullptr),mode_(mode) {
    append_many(std::move(specs),frame,layer,position);
}
// 只在当前图发生变化且需要比较优先级时，按拓扑正向/反向遍历计算 CP 与 LST。
void TaskDag::update_priorities() const {
    if (!priorities_dirty_) return;
    topology_.clear();makespan_=0;
    for (const auto & [id,entry]:nodes_) {
        entry.earliest=entry.tail=0;
        entry.topo_remaining=static_cast<std::uint32_t>(entry.task.spec.predecessors.size());
        if (!entry.topo_remaining) topology_.push_back(id);
    }
    for (std::size_t i=0;i<topology_.size();++i) {
        const auto id=topology_[i];
        const auto end=add(node(id).earliest,node(id).task.spec.cost_units);
        makespan_=std::max(makespan_,end);
        for (const auto after:node(id).successors) {
            const auto & successor=node(after);
            successor.earliest=std::max(successor.earliest,end);
            if (!--successor.topo_remaining) topology_.push_back(after);
        }
    }
    if (topology_.size()!=nodes_.size()) throw std::invalid_argument("DAG contains a cycle");
    for (auto it=topology_.rbegin();it!=topology_.rend();++it)
        for (const auto after:node(*it).successors)
            node(*it).tail=std::max(node(*it).tail,add(node(after).task.spec.cost_units,node(after).tail));
    priorities_dirty_=false;
}
// 单任务追加复用批量构图入口，节点编号在完成回收后继续递增。
std::uint32_t TaskDag::append(TaskSpec spec,std::uint64_t frame,std::uint32_t layer,std::uint64_t position) {
    std::vector<TaskSpec> specs;specs.push_back(std::move(spec));
    return append_many(std::move(specs),frame,layer,position).front();
}
// 校验批内拓扑后加入当前图；入度只统计尚未完成的前驱。
std::vector<std::uint32_t> TaskDag::append_many(std::vector<TaskSpec> specs,std::uint64_t frame,
                                               std::uint32_t layer,std::uint64_t position) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (specs.empty() || specs.size()>UINT32_MAX-next_id_) throw std::invalid_argument("invalid DAG append size");
    const auto base=next_id_,count=static_cast<std::uint32_t>(specs.size());
    auto & indegree=append_scratch_.indegree;auto & successors=append_scratch_.successors;
    auto & queue=append_scratch_.order;
    indegree.assign(count,0);queue.clear();
    if (successors.size()<count) successors.resize(count);
    for (auto & edges:successors) edges.clear();
    for (std::uint32_t i=0;i<count;++i) {
        const auto & spec=specs[i];
        if (spec.name.empty() || !spec.cost_units) throw std::invalid_argument("invalid task specification");
        for (auto it=spec.predecessors.begin();it!=spec.predecessors.end();++it) {
            const auto before=*it;
            if (before>=base+count || before==base+i || (before<base && nodes_.find(before)==nodes_.end()) ||
                std::find(spec.predecessors.begin(),it,before)!=it) throw std::invalid_argument("invalid DAG edge");
            if (before>=base) { ++indegree[i];successors[before-base].push_back(i); }
        }
    }
    for (std::uint32_t i=0;i<count;++i) if (!indegree[i]) queue.push_back(i);
    for (std::size_t i=0;i<queue.size();++i) for (const auto after:successors[queue[i]])
        if (!--indegree[after]) queue.push_back(after);
    if (queue.size()!=count) throw std::invalid_argument("DAG contains a cycle");
    std::vector<std::uint32_t> ids(count);
    for (std::uint32_t i=0;i<count;++i) {
        const auto id=base+i;ids[i]=id;
        auto & entry=nodes_.try_emplace(id).first->second;
        entry.task.spec=std::move(specs[i]);entry.origin={frame,layer,position};
    }
    for (const auto id:ids) {
        auto & entry=node(id);
        for (const auto before:entry.task.spec.predecessors) {
            auto & predecessor=node(before);
            predecessor.successors.push_back(id);
            if (predecessor.task.state!=TaskState::complete) ++entry.remaining;
        }
        if (trace_) trace_->define(frame,layer,position,mode_,id,entry.task.spec);
    }
    next_id_+=count;priorities_dirty_=true;
    return ids;
}
// 仅给尚未开始的任务补边；完成的前驱不增加执行入度。
void TaskDag::add_predecessor(std::uint32_t task,std::uint32_t before) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (task==before || nodes_.find(task)==nodes_.end() || nodes_.find(before)==nodes_.end())
        throw std::invalid_argument("invalid DAG edge");
    auto & entry=node(task);auto & predecessor=node(before);
    if (entry.task.state!=TaskState::pending) throw std::logic_error("cannot add predecessor to a started task");
    auto & edges=entry.task.spec.predecessors;
    if (std::find(edges.begin(),edges.end(),before)!=edges.end()) throw std::invalid_argument("duplicate DAG edge");
    edges.push_back(before);predecessor.successors.push_back(task);
    if (predecessor.task.state!=TaskState::complete) ++entry.remaining;
    priorities_dirty_=true;
    try { update_priorities(); }
    catch (...) {
        edges.pop_back();predecessor.successors.pop_back();
        if (predecessor.task.state!=TaskState::complete) --entry.remaining;
        priorities_dirty_=true;throw;
    }
}
// 返回当前图中的就绪任务：入度为零，再按关键路径、I/O、最小 LST 排序。
std::vector<std::uint32_t> TaskDag::ready(const std::vector<std::uint32_t> & candidates) const {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    std::vector<std::uint32_t> ids;
    const auto ready_task=[&](std::uint32_t id) {
        const auto found=nodes_.find(id);
        return found!=nodes_.end() && found->second.task.state==TaskState::pending && !found->second.remaining;
    };
    if (candidates.empty()) {
        ids.reserve(nodes_.size());
        for (const auto & [id,entry]:nodes_) if (entry.task.state==TaskState::pending && !entry.remaining) ids.push_back(id);
    } else {
        ids.reserve(candidates.size());
        for (const auto id:candidates) if (ready_task(id) && std::find(ids.begin(),ids.end(),id)==ids.end()) ids.push_back(id);
    }
    if (ids.size()<2) return ids;
    update_priorities();
    const auto critical=[&](std::uint32_t id) { return add(node(id).earliest,add(node(id).task.spec.cost_units,node(id).tail))==makespan_; };
    const auto latest=[&](std::uint32_t id) { return makespan_-add(node(id).task.spec.cost_units,node(id).tail); };
    const auto io=[](TaskResource r) {return r==TaskResource::ssd || r==TaskResource::h2d || r==TaskResource::d2h;};
    std::sort(ids.begin(),ids.end(),[&](auto a,auto b) {
        if (critical(a)!=critical(b)) return critical(a);
        if (!critical(a) && io(node(a).task.spec.resource)!=io(node(b).task.spec.resource)) return io(node(a).task.spec.resource);
        return latest(a)==latest(b)?a<b:latest(a)<latest(b);
    });
    return ids;
}
// 入度为零才可开始；局部图仍可检查同一层内的完成时间顺序。
void TaskDag::start(std::uint32_t id,std::uint64_t now,const std::string & proof) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    auto & entry=node(id);auto & record=entry.task;
    if (record.state!=TaskState::pending || entry.remaining) throw std::logic_error("task started before dependencies completed");
    for (const auto before:record.spec.predecessors) if (now<node(before).task.end_ns) throw std::logic_error("nonmonotonic task start");
    record.start_ns=now;record.state=TaskState::running;
    if (!release_completed_ && trace::enabled() && record.spec.name=="kv_d2h_ready")
        entry.range=trace::Range("KV archive completion",entry.origin.layer,entry.origin.position);
    if (trace_) trace_->event(entry.origin.frame,id,"start",now,proof);
}
// 前驱完成后逐边减少后继入度；连续图同时删除该节点及其所有相邻边。
void TaskDag::release_successors(std::uint32_t id) {
    auto & entry=node(id);
    ++completed_;
    for (const auto after:entry.successors) --node(after).remaining;
    if (!release_completed_) return;
    for (const auto before:entry.task.spec.predecessors) {
        auto & edges=node(before).successors;
        edges.erase(std::remove(edges.begin(),edges.end(),id),edges.end());
    }
    for (const auto after:entry.successors) {
        auto & edges=node(after).task.spec.predecessors;
        edges.erase(std::remove(edges.begin(),edges.end(),id),edges.end());
    }
    nodes_.erase(id);--completed_;priorities_dirty_=true;
}
// 完成证明到达后才放行后继，释放完成节点前先结束其阶段标记。
void TaskDag::complete(std::uint32_t id,std::uint64_t now,const std::string & proof,std::optional<std::uint64_t> device_ns) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    auto & entry=node(id);auto & record=entry.task;
    if (record.state!=TaskState::running || now<record.start_ns) throw std::logic_error("invalid task completion");
    record.end_ns=now;record.state=TaskState::complete;record.device_ns=device_ns;
    entry.range.finish();
    if (trace_) trace_->event(entry.origin.frame,id,"complete",now,proof,device_ns);
    release_successors(id);
}
// 可选任务放弃执行时同样释放其依赖；不伪造物理任务。
void TaskDag::skip(std::uint32_t id,std::uint64_t now,const std::string & proof) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    auto & entry=node(id);auto & record=entry.task;
    if (record.state!=TaskState::pending) throw std::logic_error("task skipped after start");
    record.start_ns=record.end_ns=now;record.state=TaskState::complete;
    if (trace_) trace_->event(entry.origin.frame,id,"skip",now,proof);
    release_successors(id);
}
// 同一份完成证明按拓扑顺序放行多个微任务，保留同步点复用。
void TaskDag::fence(const std::vector<std::uint32_t> & covered,std::uint64_t now,const std::string & proof) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (proof.empty() || covered.empty()) throw std::invalid_argument("fence requires a completion proof");
    auto ordered=covered;std::sort(ordered.begin(),ordered.end());
    if (std::adjacent_find(ordered.begin(),ordered.end())!=ordered.end()) throw std::invalid_argument("duplicate task in fence");
    for (const auto id:ordered) {
        const auto & record=node(id).task;
        if (record.state==TaskState::complete || record.state==TaskState::failed) throw std::logic_error("stale fence");
        if (record.state==TaskState::running && now<record.start_ns) throw std::logic_error("nonmonotonic fence");
        for (const auto before:record.spec.predecessors) {
            const auto & prerequisite=node(before).task;
            if (prerequisite.state!=TaskState::complete && !std::binary_search(ordered.begin(),ordered.end(),before))
                throw std::logic_error("fence does not cover a prerequisite");
            if (prerequisite.state==TaskState::complete && now<prerequisite.end_ns) throw std::logic_error("fence precedes its prerequisite");
        }
    }
    update_priorities();
    std::sort(ordered.begin(),ordered.end(),[&](auto a,auto b) {
        return node(a).earliest==node(b).earliest?a<b:node(a).earliest<node(b).earliest;
    });
    for (const auto id:ordered) {
        if (node(id).task.state==TaskState::pending) start(id,now);
        complete(id,now,proof);
    }
}
// 失败节点不会当作成功完成，也不会放行其后继。
void TaskDag::abort(std::uint64_t now) {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    for (auto & [id,entry]:nodes_) if (entry.task.state!=TaskState::complete && entry.task.state!=TaskState::failed) {
        entry.task.state=TaskState::failed;
        entry.range.finish();
        if (trace_) trace_->event(entry.origin.frame,id,"failed",now);
    }
}
// 查询当前节点是否仍在图中；已完成回收的节点不会成为新任务的前驱。
bool TaskDag::has_task(std::uint32_t id) const {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    return nodes_.find(id)!=nodes_.end();
}
// 返回本层保留记录或连续图中的在途任务，排序数据由当前图计算。
TaskRecord TaskDag::task(std::uint32_t id) const {
    std::lock_guard<std::recursive_mutex> lock(mutex_);update_priorities();
    auto record=node(id).task;
    record.latest_start=makespan_-add(record.spec.cost_units,node(id).tail);
    record.critical=add(node(id).earliest,add(record.spec.cost_units,node(id).tail))==makespan_;
    return record;
}
// 热路径只复制任务状态与当前图的优先级，不复制名称及依赖数组。
TaskSnapshot TaskDag::snapshot(std::uint32_t id) const {
    std::lock_guard<std::recursive_mutex> lock(mutex_);update_priorities();
    const auto & entry=node(id);const auto & task=entry.task;
    return {task.state,task.start_ns,task.end_ns,makespan_-add(task.spec.cost_units,entry.tail),
        add(entry.earliest,add(task.spec.cost_units,entry.tail))==makespan_,task.device_ns};
}
// 连续图为空即完成；局部图按完成计数检查，失败任务仍保持未成功结束。
bool TaskDag::finished() const {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    return completed_==nodes_.size();
}
// 创建并命名常驻工作线程，按 cpu 参数设置亲和性，等线程初始化完成后返回。
TaskWorker::TaskWorker(int cpu, const char * name) {
    thread_=std::thread([this,cpu,name=std::string(name)] {
        trace::name_thread(name.c_str());
        std::exception_ptr error;
        try { bind_thread_cpu(cpu); } catch (...) { error=std::current_exception(); }
        { std::lock_guard<std::mutex> lock(mutex_); initialization_error_=error; initialized_=true; }
        cv_.notify_all();
        if (!error) run();
    });
    std::unique_lock<std::mutex> lock(mutex_); cv_.wait(lock,[&] { return initialized_; });
    if (initialization_error_) { const auto error=initialization_error_; lock.unlock(); thread_.join(); std::rethrow_exception(error); }
}
// 等当前任务结束，通知工作线程退出，再回收线程。
TaskWorker::~TaskWorker() {
    try { join(); } catch (...) {}
    { std::lock_guard<std::mutex> lock(mutex_); stopping_ = true; }
    cv_.notify_all(); thread_.join();
}
// 投递一个后台任务并唤醒工作线程；当前任务收取完成后才能投递下一项。
void TaskWorker::submit(std::function<void()> work) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (busy_ || !work || stopping_) throw std::logic_error("worker capacity exceeded");
    work_ = std::move(work); busy_ = true; done_ = false; error_ = nullptr;
    cv_.notify_all();
}
// 等待当前任务结束、收取结果状态；任务抛出的异常在调用线程重新抛出，线程保留供下次使用。
void TaskWorker::join() {
    std::unique_lock<std::mutex> lock(mutex_);
    if (!busy_) return;
    cv_.wait(lock, [&] { return done_; });
    auto error = error_; busy_ = false; done_ = false; error_ = nullptr;
    lock.unlock(); if (error) std::rethrow_exception(error);
}
// 工作线程主循环：等待任务、执行函数、保存异常或完成状态，再通知等待方。
void TaskWorker::run() {
    for (;;) {
        std::function<void()> work;
        { std::unique_lock<std::mutex> lock(mutex_); cv_.wait(lock, [&] { return stopping_ || (busy_ && !done_ && work_); });
          if (stopping_) return;
          work = std::move(work_); }
        std::exception_ptr error;
        try { work(); } catch (...) { error = std::current_exception(); }
        { std::lock_guard<std::mutex> lock(mutex_); error_ = error; done_ = true; }
        cv_.notify_all();
    }
}
// 等待调用方关心的中间进度；ready 成立、整个任务结束或线程空闲时返回。
// 整个任务尚未结束时，调用方仍需后续 join 收尾。
void TaskWorker::wait_until(const std::function<bool()> & ready) {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait(lock, [&] { return !busy_ || done_ || ready(); });
    const auto error = error_;
    if (error) { busy_ = false; done_ = false; error_ = nullptr; }
    lock.unlock();
    if (error) std::rethrow_exception(error);
}
// 通知任务有新进度，让 wait_until 的等待方重新检查自己的 ready 条件。
void TaskWorker::notify_progress() {
    std::lock_guard<std::mutex> lock(mutex_);
    cv_.notify_all();
}
} // namespace solid

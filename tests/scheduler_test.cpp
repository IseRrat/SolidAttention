// DAG 依赖、关键路径、LST 优先级与工作线程检查。
#include "solid/scheduler.hpp"
#include "prefetch_fakes.hpp"
#include <atomic>
#include <condition_variable>
#include <iostream>

using namespace test_prefetch;
using solid::TaskResource;
namespace {
// 对照算法 1 的三层选择规则，并检查实测起止时间不会改写静态排序。
void algorithm_one_order() {
    const std::vector<solid::TaskSpec> specs{
        {"start",TaskResource::host,{}}, {"critical",TaskResource::gpu,{0}},
        {"critical-next",TaskResource::gpu,{1}}, {"critical-last",TaskResource::gpu,{2}},
        {"short-io",TaskResource::ssd,{0}}, {"host",TaskResource::host,{0}},
        {"host-next",TaskResource::host,{5}}, {"earlier-io",TaskResource::h2d,{0}},
        {"io-next",TaskResource::host,{7}}, {"join",TaskResource::host,{3,4,6,8}}};
    solid::TaskDag a(specs),b(specs);
    a.start(0,1); a.complete(0,2);
    b.start(0,100); b.complete(0,1000000);
    require(a.ready()==std::vector<std::uint32_t>{1,7,4,5},
        "Algorithm 1 must choose critical tasks, then I/O by LST, then other ready tasks");
    require(a.ready()==b.ready(),"observed task duration changed static DAG priorities");
    a.start(1,2);
    require(a.ready()==std::vector<std::uint32_t>{7,4,5},"a running predecessor unlocked its successor");
    require(a.ready({4,7}).front()==7,"I/O task with later LST outranked an earlier one");
    const solid::ReadDispatch critical{solid::ReadPriority::selected,true,10};
    const solid::ReadDispatch correction{solid::ReadPriority::correction_selected,false,0};
    require(critical.before(correction),"request category overrode critical-path priority");
    require(solid::ReadDispatch{solid::ReadPriority::deterministic,true,1}.before(critical),
        "request category overrode earlier LST");
}
void dependency_and_priority() {
    solid::TaskDag dag({{"query", TaskResource::d2h, {}, 1}, {"miss", TaskResource::ssd, {0}, 8},
        {"kv", TaskResource::gpu, {0}, 5}, {"attention", TaskResource::gpu, {1,2}, 4}, {"store", TaskResource::ssd, {2}, 1}});
    rejects([&] { dag.start(3, 0); });
    dag.start(0, 0); dag.complete(0, 1);
    require(dag.ready().front() == 1, "critical correction did not outrank noncritical work");
    dag.start(1, 1); dag.start(2, 1);
    rejects([&] { dag.fence({3}, 2, "incomplete coverage"); });
    require(dag.task(3).state == solid::TaskState::pending, "invalid shared fence partially advanced task state");
    dag.complete(2, 6); dag.start(4, 6); dag.complete(4, 7); dag.complete(1, 9);
    dag.start(3, 9); dag.complete(3, 13);
    for (std::uint32_t id=0;id<dag.size();++id) {
        const auto full=dag.task(id);
        const auto status=dag.snapshot(id);
        require(status.state==full.state && status.start_ns==full.start_ns && status.end_ns==full.end_ns &&
                status.latest_start==full.latest_start && status.critical==full.critical &&
                status.device_ns==full.device_ns && status.duration_ns()==full.duration_ns(),"lightweight task state lost scheduling or timing data");
    }
    require(dag.finished(), "longest dependency chain");
    rejects([&] { dag.complete(1, 14); });
    rejects([&] { solid::TaskDag cycle({{"a",TaskResource::host,{1},1},{"b",TaskResource::host,{0},1}}); });
    rejects([&] { solid::TaskDag duplicate({{"a",TaskResource::host,{},1},{"b",TaskResource::host,{0,0},1}}); });
    solid::TaskDag fence({{"gpu",TaskResource::gpu,{},1},{"d2h",TaskResource::d2h,{0},1}});
    fence.start(0, 5);
    rejects([&] { fence.fence({0,1}, 4, "too early"); });
    require(fence.task(0).state == solid::TaskState::running && fence.task(1).state == solid::TaskState::pending, "failed fence mutated state");
    fence.fence({0,1}, 8, "one boundary covers both");
    require(fence.finished(), "shared fence did not complete covered tasks");
    solid::TaskDag device({{"gpu",TaskResource::gpu,{},1},{"upload",TaskResource::h2d,{0},1},{"consumer",TaskResource::host,{0,1},1}});
    device.start(0,10); device.complete(0,20,"gpu_event",3);
    require(device.snapshot(0).device_ns==3 && device.snapshot(0).duration_ns()==3,"snapshot replaced GPU service time with CPU receipt time");
    rejects([&] { (void) device.snapshot(3); });
}
// 增量追加逐批对照完整重建，覆盖批内前向引用、跨帧依赖和仍未结束的旧任务。
void incremental_priority_matches_rebuild() {
    for (const bool complete_frames:{false,true}) {
        std::vector<solid::TaskSpec> all{{"root",TaskResource::host,{}}};
        solid::TaskDag incremental(all);
        incremental.start(0,0);incremental.complete(0,1);
        std::vector<std::pair<std::uint32_t,std::uint64_t>> completed{{0,1}};
        std::uint64_t now=1;
        for (std::uint32_t frame=0;frame<80;++frame) {
            const auto base=static_cast<std::uint32_t>(all.size());
            const std::uint32_t count=3+frame%7;
            std::vector<solid::TaskSpec> batch;
            for (std::uint32_t i=0;i<count;++i) {
                const auto resource=i%2 ? TaskResource::ssd : TaskResource::gpu;
                const auto deps=i==0 ? std::vector<std::uint32_t>{base+count-1} :
                    std::vector<std::uint32_t>{i==1 ? base-1 : base+i-1};
                batch.push_back({"frame-"+std::to_string(frame)+"-task-"+std::to_string(i),resource,deps,1+i%3});
            }
            all.insert(all.end(),batch.begin(),batch.end());
            const auto ids=incremental.append_many(std::move(batch),frame,frame%28,frame/28);
            require(ids.size()==count && ids.front()==base && ids.back()==base+count-1,"append changed stable task identifiers");
            solid::TaskDag reference(all);
            for (const auto & item:completed) { reference.start(item.first,item.second);reference.complete(item.first,item.second); }
            const auto compare=[&] {
                require(incremental.ready()==reference.ready(),"incremental Algorithm 1 order differs from full rebuild");
                for (std::uint32_t id=0;id<all.size();++id) {
                    const auto a=incremental.snapshot(id),b=reference.snapshot(id);
                    require(a.state==b.state,"append changed prior task state");
                    if (a.state==solid::TaskState::pending)
                        require(a.latest_start==b.latest_start && a.critical==b.critical,"incremental CP/LST differs from full rebuild");
                }
            };
            compare();
            if (complete_frames) while (!incremental.finished()) {
                const auto ready=incremental.ready();require(!ready.empty(),"valid appended batch became stuck");
                const auto id=ready.front();++now;
                incremental.start(id,now);incremental.complete(id,now);
                reference.start(id,now);reference.complete(id,now);completed.push_back({id,now});
                compare();
            }
        }
    }
}
// 收到完成证明才释放后继；完成节点当场删除，入度归零即可执行。
void completed_nodes_are_released() {
    solid::TaskDag dag({{"q",TaskResource::gpu,{}},{"read",TaskResource::ssd,{0}},
        {"kv",TaskResource::gpu,{0}},{"load",TaskResource::h2d,{1}},
        {"attention",TaskResource::gpu,{2,3},4},{"store",TaskResource::ssd,{2}}},
        nullptr,0,0,0,solid::ScheduleMode::overlap,true);
    dag.start(0,0);dag.complete(0,1);
    require(dag.size()==5 && !dag.has_task(0) && dag.ready()==std::vector<std::uint32_t>{1,2},
        "completed predecessor was retained or did not release both successors");
    dag.start(1,1);dag.start(2,1);dag.complete(2,2);
    require(!dag.has_task(2) && dag.ready()==std::vector<std::uint32_t>{5},"partial completion unlocked attention too early");
    rejects([&] {dag.start(4,2);});
    rejects([&] {dag.fence({4},2,"missing_read");});
    dag.fence({1,3},3,"read_and_upload_complete");
    require(dag.size()==2 && dag.ready()==std::vector<std::uint32_t>{4,5},"shared proof lost indegree updates or current CP order");
    dag.fence({4,5},4,"attention_and_store_complete");
    require(dag.size()==0 && dag.finished() && dag.next_id()==6,"completed frame left historical nodes in the DAG");
    rejects([&] {dag.append({"stale",TaskResource::host,{0}});});
    const auto skipped=dag.append({"unused",TaskResource::host,{}});
    require(skipped==6,"deleted task identity was reused");
    dag.skip(skipped,5,"unused_prediction");
    require(dag.size()==0 && dag.finished(),"skipped optional task stayed allocated");
    const auto failed=dag.append({"failed",TaskResource::host,{}});
    dag.append({"dependent",TaskResource::gpu,{failed}});dag.abort(6);
    require(!dag.finished() && dag.size()==2 && dag.ready().empty(),"failure was mistaken for successful completion");
}
// 每次删除完成节点后，和独立建立的“剩余任务图”核对关键路径、LST 与就绪排序。
void current_graph_priority() {
    const std::vector<solid::TaskSpec> specs{{"q",TaskResource::gpu,{},2},{"read",TaskResource::ssd,{0},5},
        {"kv",TaskResource::gpu,{0},2},{"load",TaskResource::h2d,{1},1},
        {"attention",TaskResource::gpu,{2,3},4},{"store",TaskResource::ssd,{2},2}};
    solid::TaskDag active(specs,nullptr,0,0,0,solid::ScheduleMode::overlap,true);
    std::vector<bool> done(specs.size(),false);
    for (std::uint64_t step=0;!active.finished();++step) {
        std::vector<std::uint32_t> ids,local(specs.size(),UINT32_MAX);
        for (std::uint32_t id=0;id<specs.size();++id) if (!done[id]) {local[id]=static_cast<std::uint32_t>(ids.size());ids.push_back(id);}
        std::vector<solid::TaskSpec> remaining;
        for (const auto id:ids) {
            auto spec=specs[id];spec.predecessors.clear();
            for (const auto before:specs[id].predecessors) if (!done[before]) spec.predecessors.push_back(local[before]);
            remaining.push_back(std::move(spec));
        }
        solid::TaskDag reference(std::move(remaining));
        auto ready=reference.ready();for (auto & id:ready) id=ids[id];
        require(active.ready()==ready,"live graph priority differs from remaining-task reference");
        for (const auto id:ids) {
            const auto a=active.snapshot(id),b=reference.snapshot(local[id]);
            require(a.latest_start==b.latest_start && a.critical==b.critical,"live graph retained historical CP/LST values");
        }
        require(!ready.empty(),"valid live graph became stuck");
        active.start(ready.front(),step);active.complete(ready.front(),step);done[ready.front()]=true;
    }
}
// 保持一笔旧 I/O 在途，后续 512 个 token、28 层的完成任务仍逐个回收。
void bounded_decode_graph() {
    constexpr std::uint32_t frames=512*28,tasks=14;
    solid::TaskDag dag({{"old_write",TaskResource::ssd,{}}},nullptr,0,0,0,solid::ScheduleMode::overlap,true);
    dag.start(0,0);
    std::size_t peak=dag.size();
    for (std::uint32_t frame=0;frame<frames;++frame) {
        const auto base=dag.next_id();std::vector<solid::TaskSpec> batch;
        for (std::uint32_t i=0;i<tasks;++i) batch.push_back({"decode-node-"+std::to_string(i),
            i%2?TaskResource::ssd:TaskResource::gpu,i?std::vector<std::uint32_t>{base+i-1}:std::vector<std::uint32_t>{},1});
        const auto ids=dag.append_many(std::move(batch),frame,frame%28,frame/28);
        peak=std::max(peak,dag.size());dag.fence(ids,frame+1,"frame_complete");
        require(dag.size()==1 && dag.has_task(0) && !dag.finished(),"an old in-flight task prevented completed-node reclamation");
    }
    require(dag.next_id()==1+frames*tasks && peak==tasks+1,"DAG storage grew with Decode history");
    dag.complete(0,frames+1);
    require(dag.size()==0 && dag.finished(),"final I/O completion left historical nodes allocated");
    std::cout << "Active DAG: " << frames*tasks << " appended tasks, peak " << peak << " live nodes\n";
}
void worker_overlap_and_error() {
    solid::TaskDag dag({{"q",TaskResource::host,{},1},{"ssd",TaskResource::ssd,{0},1},
                       {"kv",TaskResource::gpu,{0},1},{"attention",TaskResource::gpu,{1,2},1}});
    dag.start(0, 0); dag.complete(0, 1);
    solid::TaskWorker worker;
    std::mutex mutex; std::condition_variable cv;
    bool waiting = false, release = false;
    worker.submit([&] {
        dag.start(1, 2);
        std::unique_lock<std::mutex> lock(mutex); waiting = true; cv.notify_all();
        cv.wait(lock, [&] { return release; }); lock.unlock(); dag.complete(1, 5);
    });
    { std::unique_lock<std::mutex> lock(mutex); cv.wait(lock, [&] { return waiting; }); }
    rejects([&] { worker.submit([] {}); });
    dag.start(2, 3); // GPU work progresses while the I/O worker is deliberately pending.
    { std::lock_guard<std::mutex> lock(mutex); release = true; } cv.notify_all();
    worker.join(); dag.complete(2, 6); dag.start(3, 6); dag.complete(3, 8);
    require(dag.finished(), "bounded worker serialized independent tasks");
    worker.submit([] { throw std::runtime_error("injected worker failure"); });
    rejects([&] { worker.join(); });
    std::atomic<int> value{0};
    worker.submit([&] { value = 7; }); worker.join();
    require(value == 7, "worker did not recover after delivered failure");
}
void early_representatives() {
    const solid::KvGeometry g{1, 2, 1, 2, 24, 64, solid::KvLayout::interleaved};
    const solid::SparseBudget budget{6, 1, 2, 1};
    solid::RepresentativeIndex serial(g,4,budget), early(g,4,budget);
    for (std::uint64_t p = 0; p < 20; ++p) {
        const std::vector<float> q{p % 3 ? 1.0f : -1.0f, 0.5f, -1.0f, 0.25f};
        const std::vector<solid::Half> k{solid::to_half(static_cast<float>(p)), solid::to_half(-static_cast<float>(p))};
        serial.observe(0,p,q,k); early.observe_query(0,p,q);
        rejects([&] { early.observe_query(0,p,q); });
        const auto a = solid::select_blocks(g,budget,serial,0,p,q), b = solid::select_blocks(g,budget,early,0,p,q);
        for (std::size_t h = 0; h < a.size(); ++h) require(a[h].positions == b[h].positions, "query-only selection changed representative timing or chosen tokens");
        early.append_keys(0,p,k);
    }
}
void pending_device_reader() {
    solid::SlotTable table(1,1);
    const auto lease = *table.acquire({0,0,0,1});
    table.pin(lease,true);
    require(table.entry(0).producer && table.entry(0).readers == 1, "deferred attention did not retain producer and reader");
    table.unpin(lease);
    require(table.entry(0).state == solid::SlotState::loading, "reader rollback published unfinished upload");
    table.pin(lease,true); table.retire(lease);
    require(!table.acquire({0,0,1,1}), "device slot reused before upload completion");
    table.complete(lease);
    require(!table.acquire({0,0,1,1}), "device slot reused before attention release");
    table.unpin(lease);
    require(table.acquire({0,0,1,1}).has_value(), "released device slot remained unavailable");
}
}
int main() {
    try {
        algorithm_one_order(); dependency_and_priority(); incremental_priority_matches_rebuild(); completed_nodes_are_released(); current_graph_priority(); bounded_decode_graph();
        worker_overlap_and_error(); early_representatives(); pending_device_reader();
        std::cout << "DAG priority, shared fences, worker overlap, early representatives and deferred leases passed\n";
        return 0;
    } catch (const std::exception & e) { std::cerr << e.what() << '\n'; return 1; }
}

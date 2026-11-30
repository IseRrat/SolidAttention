// 阶段标记、线程名称和可选调度日志的开关及生命周期检查。
#include "solid/trace.hpp"
#include "solid/scheduler.hpp"
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#ifdef __linux__
#include <pthread.h>
#endif

namespace {
void check_name(const char * expected) {
#ifdef __linux__
    char actual[16]{};
    if (pthread_getname_np(pthread_self(), actual, sizeof(actual)) || std::string(actual) != expected)
        throw std::runtime_error("thread role was not applied to the OS thread");
#else
    (void) expected;
#endif
}
}
int main() {
    try {
        solid::trace::name_thread("sa.trace.main");
        check_name("sa.trace.main");
        { solid::trace::Scope phase("Prefill"); }
        solid::trace::Scope decode("Decode", UINT32_MAX, 1024);
        { solid::trace::ComputeScope q("MUL_MAT", "blk.2.attn_q.weight", "Qcur-2", nullptr); }
        { solid::trace::ComputeScope kv("MUL_MAT", "solid_fused_kv_weight", "kv_projection.L2", nullptr); }
        { solid::trace::ComputeScope k("MUL_MAT", "blk.2.attn_k.weight", "Kcur-2", nullptr); }
        { solid::trace::ComputeScope rope("ROPE", "Kcur-2", "Kcur-2", nullptr); }
        { solid::trace::ComputeScope v("MUL_MAT", "blk.2.attn_v.weight", "Vcur-2", nullptr); }
        { solid::trace::ComputeScope qk("MUL_MAT", "keys", "infllm.QK.L2", nullptr); }
        { solid::trace::ComputeScope softmax("SOFT_MAX", "logits", "infllm.softmax.L2", nullptr); }
        { solid::trace::ComputeScope pv("MUL_MAT", "values", "infllm.PV.L2", nullptr); }
        // 只开 NVTX、不打开调度 JSON，也应得到一条归档完成确认标记，区别于实际复制。
        const std::vector<solid::TaskSpec> tasks{{"q",solid::TaskResource::gpu,{}},
            {"kv_d2h_ready",solid::TaskResource::d2h,{0}}};
        solid::TaskDag local(tasks,nullptr,1,7,2048);
        solid::TaskDag continuous(tasks,nullptr,1,7,2048,solid::ScheduleMode::sync_reuse,true);
        for (auto * dag:{&local,&continuous}) {dag->start(0,0);dag->complete(0,0);dag->start(1,0);dag->complete(1,0);}
        solid::TaskDag aborted(tasks,nullptr,2,8,4096);
        aborted.start(0,0);aborted.complete(0,0);aborted.start(1,0);aborted.abort(0);
        std::shared_ptr<solid::trace::Batch> current, receipt;
        {
            solid::trace::BatchContext batch(current, "SSD->CPU Prefetch", 2, 1024);
            receipt = current;
            if (receipt) { receipt->submitted(); receipt->submitted(); }
        }
        if (current) throw std::runtime_error("I/O context leaked past request planning");
        solid::trace::Range asynchronous("GPU->CPU Store", 2, 1024);
        auto transferred=std::make_shared<solid::trace::Range>(std::move(asynchronous));
        solid::TaskWorker coordinator(-1,"sa.coordinator");
        coordinator.submit([transferred, receipt=std::move(receipt)]() mutable {
            check_name("sa.coordinator");
            solid::trace::Scope layer("CPU->GPU Load",2,1024);
            receipt.reset();
            transferred->finish();
        });
        coordinator.join();
        std::cout << "thread role names, cross-thread ranges and stage annotations passed\n";
        return 0;
    } catch (const std::exception & error) { std::cerr << error.what() << '\n'; return 1; }
}

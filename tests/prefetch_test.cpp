// 预测命中、缺失补读、主机槽位与异步写回检查。
#include "prefetch_fakes.hpp"
#include <iostream>
#include <numeric>
#include <set>

using namespace test_prefetch;
namespace {
void slots() {
    solid::SlotTable table(1, 1);
    const solid::BlockIdentity a{0, 0, 0, 1}, b{0, 0, 1, 1};
    const auto first = *table.acquire(a);
    require(!table.retire(first) && !table.acquire(b), "loading slot became reusable after cancel request");
    require(table.complete(first), "read completion lost");
    const auto second = *table.acquire(b);
    require(first.slot == second.slot && first.generation < second.generation, "slot generation did not advance");
    require(!table.complete(first), "stale completion accepted");
    table.complete(second);
    table.pin(second);
    table.pin(second);
    require(!table.retire(second) && !table.acquire(a), "pinned slot became reusable");
    table.unpin(second);
    require(!table.acquire(a), "first of two readers released the slot");
    table.unpin(second);
    const auto third = *table.acquire(a);
    rejects([&] { table.unpin(second); });
    require(!table.complete(second) && table.complete(third), "old generation affected new slot");
}
void prefix() {
    const solid::KvGeometry g{1, 2, 2, 4, 16, 64, solid::KvLayout::interleaved};
    auto file = std::make_unique<File>();
    auto reader = std::make_unique<Reader>(file.get());
    auto * observe = reader.get();
    solid::FileKvStore store(g, std::move(file), 32);
    fill(store, 6);
    solid::Prefetcher prefetch(store, {8, 1, 2, 1}, 2, std::move(reader));
    prefetch.begin(0, 6);
    prefetch.wait_reads();
    require(!prefetch.pending_reads() && observe->pending.empty(), "batch upload boundary left SSD reads in flight");
    const auto reads = observe->stats().read_requests;
    store.append_interleaved(0, 6, token(g, 0, 6));
    std::vector<solid::HeadSelection> selected(2);
    for (auto & head : selected) { head.positions.resize(7); std::iota(head.positions.begin(), head.positions.end(), 0); }
    const auto leases = prefetch.resolve(0, 6, selected);
    verify(store, prefetch, leases);
    require(observe->stats().read_requests == reads, "dirty tail refresh reread an immutable committed prefix");
    require(prefetch.stats().refreshed_blocks == 2, "tail version not refreshed");
    rejects([&] { prefetch.begin(0, 7); });
    for (const auto & lease : leases) prefetch.unpin(lease);
    observe->duplicate = solid::ReadCompletion{999999, 8};
    prefetch.poll();
    require(prefetch.stats().stale_completions == 1, "stale notification was not ignored");
    prefetch.finish();
}
void wrong_predictions() {
    const solid::KvGeometry g{2, 1, 2, 1, 32, 64, solid::KvLayout::interleaved};
    auto file = std::make_unique<File>();
    auto reader = std::make_unique<Reader>(file.get());
    auto * observe = reader.get();
    solid::FileKvStore store(g, std::move(file), 8);
    fill(store, 8);
    solid::Prefetcher prefetch(store, {6, 1, 1, 1}, 6, std::move(reader));
    const auto run = [&](std::uint32_t layer, std::uint64_t p, const std::vector<std::uint64_t> & positions) {
        prefetch.begin(layer, p);
        store.append_interleaved(layer, p, token(g, layer, p));
        const auto leases = prefetch.resolve(layer, p, {{positions, {}}});
        verify(store, prefetch, leases);
        for (const auto & lease : leases) prefetch.unpin(lease);
    };
    run(0, 8, {0, 1, 2, 3, 4, 8});
    run(1, 8, {0, 1, 2, 3, 4, 8});
    run(0, 9, {0, 5, 6, 7, 8, 9});
    require(prefetch.stats().unused_blocks >= 4 && observe->stats().cancel_requests > 0, "incorrect predictions were not cancelled and overwritten");
    require(prefetch.stats().inflight_hits > 0 && prefetch.stats().missing_blocks > 0, "inflight hit or missing correction missing");
    prefetch.finish();
    require(observe->pending.empty(), "finish left original reads alive");
}
void read_error(solid::KvLayout layout) {
    const solid::KvGeometry g{1, 1, 2, 1, 16, 64, layout};
    auto file = std::make_unique<File>();
    auto reader = std::make_unique<Reader>(file.get());
    reader->fail_next = true;
    solid::FileKvStore store(g, std::move(file), 8);
    fill(store, 6);
    solid::Prefetcher prefetch(store, {4, 1, 1, 1}, 4, std::move(reader));
    prefetch.begin(0, 6);
    store.append_interleaved(0, 6, token(g, 0, 6));
    rejects([&] { (void) prefetch.resolve(0, 6, {{{0, 1, 2, 6}, {}}}); });
    rejects([&] { prefetch.begin(0, 7); });
}
void capacity() {
    const solid::KvGeometry g{1, 1, 2, 1, 16, 64, solid::KvLayout::interleaved};
    solid::MemoryKvStore store(g);
    fill(store, 6);
    solid::Prefetcher host(store, {4, 1, 1, 1}, 2, std::make_unique<Reader>());
    host.begin(0, 6);
    store.append_interleaved(0, 6, token(g, 0, 6));
    rejects([&] { (void) host.resolve(0, 6, {{{0, 1, 2, 6}, {}}}); });
    host.finish();
}
void on_demand_only() {
    const solid::KvGeometry g{2,1,2,1,16,64,solid::KvLayout::interleaved};
    auto file=std::make_unique<File>();
    auto reader=std::make_unique<Reader>(file.get());
    auto * observe=reader.get();
    solid::FileKvStore store(g,std::move(file),8);
    fill(store,6);
    solid::Prefetcher host(store,{4,1,1,1},4,std::move(reader),{},false);
    for (std::uint64_t p=6;p<8;++p) for (std::uint32_t layer=0;layer<2;++layer) {
        const auto reads=observe->stats().read_requests;
        host.begin(layer,p);
        host.poll();
        require(observe->stats().read_requests==reads && !host.pending_reads(),"disabled lookahead submitted an early SSD read");
        store.append_interleaved(layer,p,token(g,layer,p));
        const auto leases=host.resolve(layer,p,{{{0,1,p-1,p},{}}});
        verify(store,host,leases);
        require(observe->stats().read_requests>reads,"on-demand correction skipped committed SSD rows");
        for (const auto & lease:leases) host.unpin(lease);
    }
    require(!host.stats().ahead_enabled && host.stats().predicted_blocks==0 && host.stats().formal_resolutions==4,
        "lookahead ablation changed formal loading or prediction counters");
    host.finish();
}
void device() {
    const solid::KvGeometry g{1, 1, 2, 1, 16, 64, solid::KvLayout::interleaved};
    solid::MemoryKvStore store(g);
    fill(store, 6);
    solid::Prefetcher host(store, {4, 1, 1, 1}, 4, std::make_unique<Reader>());
    Transport transport;
    solid::DeviceCache cache(host, g, 2, transport);
    host.begin(0, 6);
    cache.prefetch_ready();
    // The host source of the queued H2D cannot be recycled even though SSD I/O is complete.
    store.append_interleaved(0, 6, token(g, 0, 6));
    rejects([&] { host.begin(0, 7); });
    cache.wait_transfers();
    const std::vector<solid::HeadSelection> first{{{0, 1, 2, 6}, {}}};
    auto leases = host.resolve(0, 6, first);
    const auto mask = cache.prepare(leases, first);
    for (const auto & lease : leases) host.unpin(lease);
    const auto zero = *cache.find({0, 0, 0, 1}), one = *cache.find({0, 0, 1, 1});
    const auto zero_bytes = transport.memory.at(zero.slot), one_bytes = transport.memory.at(one.slot);
    require(std::count(mask.begin(), mask.end(), solid::Half{0}) == 8, "GQA masks lost selected token identities");
    require(!cache.attention_complete(cache.attention_epoch() + 1), "stale attention event released slots");
    rejects([&] { cache.prefetch_ready(); });
    require(cache.attention_complete(cache.attention_epoch()), "attention did not release readers");
    host.begin(0, 7);
    store.append_interleaved(0, 7, token(g, 0, 7));
    const std::vector<solid::HeadSelection> second{{{0, 1, 3, 7}, {}}};
    leases = host.resolve(0, 7, second);
    (void) cache.prepare(leases, second);
    for (const auto & lease : leases) host.unpin(lease);
    require(*cache.find({0, 0, 0, 1}) == zero && *cache.find({0, 0, 1, 1}) == one, "valid device blocks moved during correction");
    require(transport.memory.at(zero.slot) == zero_bytes && transport.memory.at(one.slot) == one_bytes, "valid device payload was rewritten");
    cache.attention_complete(cache.attention_epoch());
    cache.finish(); host.finish();
    require(cache.stats().uploads == 6 && cache.stats().reused_blocks >= 3, "device upload/hit accounting");
}
void deferred_device() {
    const solid::KvGeometry g{1, 1, 2, 1, 16, 64, solid::KvLayout::interleaved};
    solid::MemoryKvStore store(g);
    fill(store, 6);
    solid::Prefetcher host(store, {4, 1, 1, 1}, 4, std::make_unique<Reader>());
    Transport transport;
    solid::DeviceCache cache(host, g, 2, transport);
    host.begin(0, 6);
    store.append_interleaved(0, 6, token(g, 0, 6));
    const std::vector<solid::HeadSelection> selection{{{0, 1, 2, 6}, {}}};
    auto leases = host.resolve(0, 6, selection);
    (void) cache.prepare(leases, selection, true);
    for (const auto & lease : leases) host.unpin(lease);
    require(transport.memory.empty() && !transport.copies.empty(), "deferred prepare waited for the copies");
    rejects([&] { (void) cache.attention_complete(cache.attention_epoch()); });
    rejects([&] { host.begin(0, 7); });
    cache.wait_history_ready();
    require(transport.copies.empty() && transport.memory.size() == leases.size(), "batch acknowledgment lost copy receipts");
    rejects([&] { cache.prefetch_ready(); });
    require(cache.attention_complete(cache.attention_epoch()), "completed batch left the future attention reader unavailable");
    cache.finish(); host.finish();
}
// 上传完成即可把 CPU 源缓冲交给下一层 SSD 读；GPU 槽位仍保留给本层 attention。
void next_layer_read_during_attention() {
    struct Delayed final:solid::DeviceTransport {
        struct Copy {std::uint32_t slot;const solid::Half * source;std::size_t count;bool done=false;};
        std::map<std::uint64_t,Copy> pending;
        std::map<std::uint32_t,std::vector<solid::Half>> memory;
        std::uint64_t next=1;
        std::uint64_t upload(std::uint32_t slot,const solid::KvBlock & block) override {
            const auto id=next++;pending.emplace(id,Copy{slot,block.storage(),block.storage_size()});return id;
        }
        bool complete(std::uint64_t id,bool wait) override {
            auto & copy=pending.at(id);
            if (!copy.done && !wait) return false;
            if (!copy.done) memory[copy.slot].assign(copy.source,copy.source+copy.count);
            pending.erase(id);return true;
        }
        void drain() override {
            for (auto & [id,copy]:pending) if (!copy.done) {memory[copy.slot].assign(copy.source,copy.source+copy.count);copy.done=true;}
        }
        std::uint64_t resident_bytes() const override {return 4096;}
    } transport;
    const solid::KvGeometry g{2,1,2,2,16,64,solid::KvLayout::interleaved};
    auto file=std::make_unique<File>();auto reader=std::make_unique<Reader>(file.get(),2);auto * io=reader.get();
    solid::FileKvStore store(g,std::move(file),16);fill(store,6);
    solid::Prefetcher host(store,{4,1,1,1},3,std::move(reader));
    const auto elements=static_cast<std::size_t>(g.block_tokens)*2*g.dimension;
    auto bank=std::make_shared<std::vector<solid::Half>>(3*elements);
    std::vector<solid::Half *> addresses;for (std::size_t i=0;i<3;++i) addresses.push_back(bank->data()+i*elements);
    host.bind_shared_blocks(addresses,bank,true);
    solid::DeviceCache cache(host,g,1,transport);
    host.begin(0,6);store.append_interleaved(0,6,token(g,0,6));
    const std::vector<solid::HeadSelection> selection{{{0,1,2,6},{}}};
    const auto leases=host.resolve(0,6,selection);
    std::map<std::uint32_t,std::vector<solid::Half>> expected;
    (void) cache.prepare(leases,selection,true);
    for (const auto & lease:leases) {
        const auto & block=host.block(lease);expected[cache.find(lease.identity)->slot].assign(block.storage(),block.storage()+block.storage_size());host.unpin(lease);
    }
    const auto reads=io->submitted.size();
    host.begin(1,6);host.poll();
    require(io->submitted.size()==reads && host.pending_reads(),"next-layer SSD read overwrote an in-flight H2D source");
    cache.wait_history_ready();host.poll();
    require(io->submitted.size()>reads && cache.attention_pending(),"next-layer SSD read waited for current attention completion");
    host.wait_reads();
    require(transport.memory==expected,"next-layer SSD read corrupted the current GPU KV bank");
    rejects([&] {cache.prefetch_ready();});
    require(cache.attention_complete(cache.attention_epoch()),"current GPU readers were released before their completion proof");
    cache.prefetch_ready();cache.finish();host.finish();
}
void batched_device() {
    const solid::KvGeometry g{1, 1, 2, 1, 16, 64, solid::KvLayout::interleaved};
    solid::MemoryKvStore store(g);
    fill(store, 6);
    solid::Prefetcher host(store, {4, 1, 1, 1}, 4, std::make_unique<Reader>(),{},false);
    Transport transport;
    transport.batch_uploads=true;
    solid::DeviceCache cache(host,g,2,transport);
    host.begin(0,6);
    const auto leases=host.resolve_history(0,6,{{{0,1,2,6},{}}},
        [&](const auto & plan) { cache.begin_stage(plan); },{},{},false,
        [&](const auto & ready) {
            transport.fail_upload=true;
            rejects([&] { cache.stage_ready_batch(ready,{}); });
            transport.fail_upload=false;
            cache.stage_ready_batch(ready,{});
        });
    require(transport.copies.size()==1 && transport.copies.begin()->second.size()==leases.size() && leases.size()==3,
            "ready history blocks did not share one completion receipt");
    require(transport.memory.empty(),"batched upload completed before requested");
    for (const auto & lease:leases) host.unpin(lease);
    rejects([&] { host.finish(); });
    cache.wait_transfers();
    for (const auto & lease:leases) {
        const auto device=cache.find(lease.identity);
        require(device && transport.memory.at(device->slot)==host.block(lease).data,"batch payload or slot identity changed");
    }
    cache.stage_ready_batch(leases,{});
    require(transport.copies.empty() && cache.stats().uploads==leases.size(),"resident blocks were uploaded again");
    cache.finish();
    host.finish();
}
// 相同清单分别整批、逐次、乱序收取回执，实际上传的分组和目标槽位必须一致。
void fixed_upload_groups() {
    using Group=std::vector<std::pair<std::uint32_t,std::uint64_t>>;
    struct GroupTransport final:Transport {
        bool merge=true,fixed=true;
        std::vector<Group> submitted;
        bool coalesces_uploads() const override { return merge; }
        bool fixed_upload_groups() const override { return fixed; }
        std::uint64_t upload_batch(const std::vector<solid::DeviceUpload> & blocks) override {
            const auto ticket=Transport::upload_batch(blocks);
            Group group;
            for (const auto & block:blocks) group.emplace_back(block.slot,block.block->first_position);
            submitted.push_back(std::move(group));
            return ticket;
        }
    };
    for (const bool coalesce:{false,true}) {
        std::map<std::pair<std::uint32_t,std::uint64_t>,std::uint32_t> expected_slots;
        for (int delivery=0;delivery<3;++delivery) {
            const solid::KvGeometry g{1,2,2,1,16,64,solid::KvLayout::interleaved};
            auto file=std::make_unique<File>();
            auto reader=std::make_unique<Reader>(file.get(),delivery==2?64:1);
            reader->reverse=delivery==2;
            solid::FileKvStore store(g,std::move(file),32); fill(store,6);
            solid::Prefetcher host(store,{8,1,1,1},8,std::move(reader));
            GroupTransport transport; transport.batch_uploads=true; transport.merge=coalesce;
            solid::DeviceCache cache(host,g,2,transport); host.begin(0,6);
            bool streamed=false;
            if (delivery==0) { host.wait_reads(); cache.prefetch_ready(); }
            else while (host.pending_reads()) {
                host.poll(true); cache.prefetch_ready();
                streamed|=host.pending_reads() && !transport.submitted.empty();
            }
            if (delivery==1) require(streamed,"fixed groups waited for every SSD group instead of their own members");
            cache.wait_transfers();
            require(cache.stats().uploads==host.prediction_plan().size(),"streaming prefetch did not upload every predicted block");
            std::map<std::pair<std::uint32_t,std::uint64_t>,std::uint32_t> actual_slots;
            for (const auto & id:host.prediction_plan()) {
                solid::KvBlock block; store.read(id.layer,id.head,id.block,block);
                const auto device=cache.find(id);
                require(device && transport.memory.at(device->slot)==block.data,"fixed upload group changed its payload");
                actual_slots.emplace(std::make_pair(id.head,id.block),device->slot);
            }
            if (delivery==0) expected_slots=actual_slots;
            else require(expected_slots==actual_slots,"readiness order changed a predicted block destination slot");
            cache.finish(); host.finish();
        }
    }
    // 正式补读也使用同一规划器，整批与零散回执产生同一清单。
    std::vector<Group> expected;
    for (int delivery=0;delivery<3;++delivery) {
        const solid::KvGeometry g{1,2,2,1,16,64,solid::KvLayout::interleaved};
        solid::MemoryKvStore store(g); fill(store,8);
        solid::Prefetcher host(store,{6,1,1,1},6,std::make_unique<Reader>(),{},false);
        GroupTransport transport; transport.batch_uploads=true;
        solid::DeviceCache cache(host,g,2,transport);host.begin(0,8);
        auto leases=host.resolve_history(0,8,{{{0,1,2,4,5,8},{}},{{0,1,2,4,5,8},{}}},
            [&](const auto & plan) { cache.begin_stage(plan); });
        if (delivery==0) cache.stage_ready_batch(leases,{});
        else {
            auto ready=leases;
            if (delivery==2) std::reverse(ready.begin(),ready.end());
            for (const auto & lease:ready) cache.stage_ready_batch({lease},{});
        }
        cache.wait_transfers();
        require(transport.submitted.size()==2,"formal correction groups did not merge contiguous host/device slots");
        std::sort(transport.submitted.begin(),transport.submitted.end());
        if (delivery==0) expected=transport.submitted;
        else require(expected==transport.submitted,"formal correction completion order changed transfers");
        for (const auto & lease:leases) host.unpin(lease);
        cache.finish();host.finish();
    }
    // 预测只读完一部分时进入正式纠错，仍须正确补齐最终工作集。
    for (const bool finish_prediction:{true,false}) {
        const solid::KvGeometry g{1,1,2,1,16,64,solid::KvLayout::interleaved};
        auto file=std::make_unique<File>();auto reader=std::make_unique<Reader>(file.get(),1);
        reader->reverse=false;
        solid::FileKvStore store(g,std::move(file),32);fill(store,8);
        solid::Prefetcher host(store,{8,1,1,1},8,std::move(reader));
        GroupTransport transport;transport.batch_uploads=true;
        solid::DeviceCache cache(host,g,1,transport);host.begin(0,8);
        if (finish_prediction) host.wait_reads();else host.poll(true);
        cache.prefetch_ready();
        const std::vector<solid::HeadSelection> actual{{{0,1,2,4,5,6,7,8},{}}};
        auto past=host.resolve_history(0,8,actual,
            [&](const auto & ids) {cache.begin_stage(ids);},{},{},false,
            [&](const auto & ready) {cache.stage_ready_batch(ready,{});});
        for (const auto & lease:past) host.unpin(lease);
        store.append_interleaved(0,8,token(g,0,8));
        auto all=host.resolve(0,8,actual);(void) cache.prepare(all,actual);
        for (const auto & lease:all) {
            const auto device=cache.find(lease.identity);
            require(device && transport.memory.at(device->slot)==host.block(lease).data,"prediction/correction lost a fixed-group payload");
            host.unpin(lease);
        }
        cache.attention_complete(cache.attention_epoch());cache.finish();host.finish();
    }
    // 完整 Prefetch 结束后才进入正式纠错，预测命中不再与 Load 混在同一上传批次。
    {
        const solid::KvGeometry g{1,1,2,1,16,64,solid::KvLayout::interleaved};
        auto file=std::make_unique<File>();auto reader=std::make_unique<Reader>(file.get());
        solid::FileKvStore store(g,std::move(file),32);fill(store,8);
        solid::Prefetcher host(store,{8,1,1,1},8,std::move(reader));
        GroupTransport transport;transport.batch_uploads=true;
        solid::DeviceCache cache(host,g,2,transport);host.begin(0,8);host.wait_reads();
        cache.prefetch_ready();cache.wait_transfers();
        const std::vector<solid::HeadSelection> actual{{{0,2,4,5,8},{}}};
        auto leases=host.resolve_history(0,8,actual,
            [&](const auto & ids) {cache.begin_stage(ids);},{},{},false,
            [&](const auto & ready) {cache.stage_ready_batch(ready,{});});
        cache.wait_transfers();
        require(cache.stats().uploads==leases.size() && transport.submitted.size()==2,"formal Load group waited for a block owned by Prefetch");
        for (const auto & lease:leases) {
            solid::KvBlock expected;store.read(0,0,lease.identity.block,expected);
            const auto device=cache.find(lease.identity);
            require(device && transport.memory.at(device->slot)==expected.data,"mixed Prefetch/Load working set lost a payload");
            host.unpin(lease);
        }
        cache.finish();host.finish();
    }
    // Naive 等整批就绪后直接大块提交，不经过逐组就绪队列。
    {
        const solid::KvGeometry g{1,2,2,1,16,64,solid::KvLayout::interleaved};
        solid::MemoryKvStore store(g);fill(store,6);
        solid::Prefetcher host(store,{8,1,1,1},8,std::make_unique<Reader>());
        GroupTransport transport;transport.batch_uploads=true;transport.fixed=false;
        solid::DeviceCache cache(host,g,2,transport);host.begin(0,6);
        host.wait_reads();cache.prefetch_ready();
        require(transport.submitted.size()==1 && transport.submitted.front().size()==12,"Naive bulk prefetch was split into fixed streaming groups");
        cache.wait_transfers();cache.finish();host.finish();
    }
}
}
void selected_first(solid::KvLayout layout,std::size_t capacity) {
    const solid::KvGeometry g{2,2,2,1,32,64,layout};
    auto file=std::make_unique<File>(); auto reader=std::make_unique<Reader>(file.get(),capacity);
    auto * observe=reader.get(); solid::FileKvStore store(g,std::move(file),16); fill(store,8);
    solid::Prefetcher host(store,{6,1,2,1},6,std::move(reader));
    const std::vector<solid::HeadSelection> prior{{{0,2,4,6,7,8},{}},{{0,3,5,6,7,8},{}}};
    for (std::uint32_t layer=0;layer<2;++layer) {
        host.begin(layer,8); store.append_interleaved(layer,8,token(g,layer,8));
        const auto leases=host.resolve(layer,8,prior);
        for (const auto & lease:leases) host.unpin(lease);
    }
    const auto first=observe->submitted.size();
    host.begin(0,9);
    const std::vector<solid::HeadSelection> actual{{{0,2,4,6,8,9},{}},{{0,3,5,6,8,9},{}}};
    const auto leases=host.resolve_history(0,9,actual); verify(store,host,leases);
    std::set<std::uint64_t> selected_offsets;
    for (std::uint32_t head=0;head<2;++head) for (const auto block:head?std::vector<int>{3,5,6}:std::vector<int>{2,4,6}) {
        solid::KvBlock data;
        for (const auto & segment:store.plan_read(0,head,block,data)) selected_offsets.insert(segment.file_offset);
    }
    require(observe->submitted.size()>first+selected_offsets.size(),"priority test omitted deterministic reads");
    for (std::size_t i=0;i<selected_offsets.size();++i) require(selected_offsets.count(observe->submitted[first+i].offset),"init/local passed a selected block from another head");
    require(leases.size()==10,"priority dispatch changed predicted membership");
    for (const auto & lease:leases) host.unpin(lease);
    host.finish();
}
void streaming(bool fail_upload) {
    const solid::KvGeometry g{1,1,2,1,16,64,solid::KvLayout::interleaved};
    auto file=std::make_unique<File>(); auto reader=std::make_unique<Reader>(file.get(),1);
    auto * observe=reader.get(); solid::FileKvStore store(g,std::move(file),8); fill(store,6);
    solid::Prefetcher host(store,{4,1,1,1},4,std::move(reader));
    Transport transport;
    solid::DeviceCache cache(host,g,2,transport); host.begin(0,6);
    const std::vector<solid::HeadSelection> actual{{{0,1,2,6},{}}};
    bool overlapped=false; std::size_t callbacks=0;
    const auto resolve=[&] {
        return host.resolve_history(0,6,actual,
            [&](const std::vector<solid::BlockIdentity> & plan) { cache.begin_stage(plan); },
            [&](const solid::SlotLease & lease) {
                ++callbacks; overlapped|=!observe->pending.empty();
                transport.fail_upload=fail_upload && callbacks==2;
                cache.stage_ready(lease);
            });
    };
    if (fail_upload) rejects([&] { (void) resolve(); });
    else {
        const auto leases=resolve();
        require(callbacks==leases.size() && overlapped && !transport.copies.empty(),"ready blocks waited for the full SSD batch");
        for (const auto & lease:leases) host.unpin(lease);
        cache.wait_transfers();
        for (const auto & lease:leases) {
            const auto device=cache.find(lease.identity); require(device.has_value(),"streamed device block lost");
            require(transport.memory.at(device->slot)==host.block(lease).data,"streamed copy used released source");
        }
    }
    cache.finish(); host.finish();
}
void completion_delivery(solid::KvLayout layout,bool fail_upload) {
    const solid::KvGeometry g{1,1,2,1,16,64,layout};
    auto file=std::make_unique<File>(); auto reader=std::make_unique<Reader>(file.get(),8);
    auto * observe=reader.get(); reader->auto_complete=true; reader->reverse=false;
    solid::FileKvStore store(g,std::move(file),8); fill(store,6);
    solid::Prefetcher host(store,{4,1,1,1},4,std::move(reader),{},false);
    Transport transport; transport.batch_uploads=true;
    solid::DeviceCache cache(host,g,2,transport); host.begin(0,6);
    std::size_t callbacks=0;
    const auto resolve=[&] { return host.resolve_history(0,6,{{{0,1,2,6},{}}},
        [&](const std::vector<solid::BlockIdentity> & plan) { cache.begin_stage(plan); },
        [&](const solid::SlotLease & lease) {
            ++callbacks;
            const auto segments=layout==solid::KvLayout::separate?2u:1u;
            require(observe->counters.completed_reads==callbacks*segments,"upload deferred until other ready CQEs were drained");
            transport.fail_upload=fail_upload && callbacks==2;
            cache.stage_ready_completion(lease,{});
            require(transport.completion_polls==0,"completion upload rescanned outstanding transfers per block");
        },{},false,{},false,true); };
    if (fail_upload) rejects([&] { (void) resolve(); });
    else {
        const auto leases=resolve();
        require(callbacks==3 && transport.copies.size()==3,"per-completion uploads were combined or lost");
        for (const auto & lease:leases) host.unpin(lease);
        cache.wait_transfers();
        for (const auto & lease:leases) require(transport.memory.at(cache.find(lease.identity)->slot)==host.block(lease).data,"completion upload source lifetime");
    }
    cache.finish(); host.finish();
}
void late_prediction_hit_remains_prefetch() {
    const solid::KvGeometry g{2,1,2,2,16,64,solid::KvLayout::interleaved};
    const auto elements=static_cast<std::size_t>(g.block_tokens)*2*g.dimension;
    auto file=std::make_unique<File>();
    auto reader=std::make_unique<Reader>(file.get(),8);
    auto * observe=reader.get();
    observe->reverse=false;
    solid::FileKvStore store(g,std::move(file),16);
    fill(store,6);
    solid::Prefetcher host(store,{6,1,3,1},2,std::move(reader));
    auto bank=std::make_shared<std::vector<solid::Half>>(2*elements);
    host.bind_shared_blocks({bank->data(),bank->data()+elements},bank,true);

    host.begin(0,6);
    const auto old=host.resolve_history(0,6,{{{0,1,2,3},{}}});
    require(old.size()==2,"late prediction fixture did not occupy both shared slots");
    const auto submitted=observe->submitted.size();
    host.begin(1,6);
    require(observe->submitted.size()==submitted && host.pending_predictions(),
            "blocked predictions were admitted or dropped before formal selection");
    for (const auto & lease:old) host.unpin(lease);

    const auto misses=host.stats().missing_blocks;
    bool pending_at_miss=false,pending_at_hit=false;
    const auto leases=host.resolve_history(1,6,{{{2,4,5},{}}},{},
        [&](const solid::SlotLease & lease) {
            if (lease.identity.block==1) {
                pending_at_miss=host.pending_predictions();
            } else if (lease.identity.block==2) {
                pending_at_hit=!host.pending_predictions();
            }
        });
    require(pending_at_miss && pending_at_hit,"late predicted hit left the Prefetch lifecycle early");
    require(host.stats().missing_blocks==misses+1,"late predicted hit was counted as a formal missing load");
    for (const auto & lease:leases) {
        solid::KvBlock expected;
        store.read(lease.identity.layer,lease.identity.head,lease.identity.block,expected);
        const auto & block=host.block(lease);
        require(block.storage_size()==expected.data.size() &&
                std::equal(expected.data.begin(),expected.data.end(),block.storage()),
                "late prediction returned stale shared KV data");
        host.unpin(lease);
    }
    host.finish();
}
void shared_prediction_admission(std::uint32_t slots) {
    const solid::KvGeometry g{2,1,2,2,16,64,solid::KvLayout::interleaved};
    const auto elements=static_cast<std::size_t>(g.block_tokens)*2*g.dimension;
    auto file=std::make_unique<File>(); auto reader=std::make_unique<Reader>(file.get(),8); auto * observe=reader.get();
    solid::FileKvStore store(g,std::move(file),16); fill(store,6);
    solid::Prefetcher host(store,{6,1,3,1},slots,std::move(reader));
    auto bank=std::make_shared<std::vector<solid::Half>>(slots*elements);
    std::vector<solid::Half *> addresses;
    for (std::uint32_t i=0;i<slots;++i) addresses.push_back(bank->data()+i*elements);
    host.bind_shared_blocks(addresses,bank,true);
    const std::vector<solid::HeadSelection> actual{{{0,1,2,4,5,6},{}}};
    host.begin(0,6);
    const auto old=host.resolve_history(0,6,actual);
    require(old.size()==3,"shared admission needs three attention readers");
    std::vector<std::vector<solid::Half>> snapshots;
    for (const auto & lease:old) {
        const auto & block=host.block(lease);
        snapshots.emplace_back(block.storage(),block.storage()+block.storage_size());
    }
    const auto before=observe->submitted.size();
    host.begin(1,6); // Must not wait for the previous attention's readers.
    observe->auto_complete=true; host.poll(); observe->auto_complete=false;
    require(observe->submitted.size()==before+(slots-3),"free shared slots were not admitted before attention completed");
    require(host.pending_reads(),"blocked shared predictions were dropped");
    for (std::size_t i=0;i<old.size();++i) require(std::equal(snapshots[i].begin(),snapshots[i].end(),addresses[old[i].slot]),
        "prediction overwrote a live shared attention reader");
    host.unpin(old.front()); host.poll();
    require(observe->submitted.size()==before+(slots-2),"released shared slot did not resume prediction admission");
    for (std::size_t i=1;i<old.size();++i) {
        require(std::equal(snapshots[i].begin(),snapshots[i].end(),addresses[old[i].slot]),"partial release exposed another reader");
        host.unpin(old[i]);
    }
    const auto next=host.resolve_history(1,6,actual);
    for (const auto & lease:next) {
        solid::KvBlock expected; store.read(1,0,lease.identity.block,expected);
        const auto & block=host.block(lease);
        require(block.storage_size()==expected.data.size() && std::equal(expected.data.begin(),expected.data.end(),block.storage()),
                "deferred shared read returned stale layer data");
        host.unpin(lease);
    }
    host.finish();
}
// Prefetch 收尾期间，已读好的完整块必须先上传，不能等待其余 SSD 读完。
void finish_prefetch_streams_tail() {
    for (const auto layout:{solid::KvLayout::interleaved,solid::KvLayout::separate})
    for (const bool individual:{false,true}) for (const bool already_ready:{false,true}) {
        const solid::KvGeometry g{1,2,2,1,16,64,layout};
        auto file=std::make_unique<File>();
        auto reader=std::make_unique<Reader>(file.get(),64);
        auto * observe=reader.get();reader->reverse=false;
        solid::FileKvStore store(g,std::move(file),32);fill(store,8);
        solid::Prefetcher host(store,{8,1,1,1},8,std::move(reader));
        Transport transport;transport.batch_uploads=true;
        solid::DeviceCache cache(host,g,2,transport);host.begin(0,8);
        const auto segments=layout==solid::KvLayout::interleaved?1u:2u;
        if (already_ready) for (unsigned i=0;i<segments;++i) host.poll(true);
        bool overlapped=false;
        observe->before_wait=[&] {
            if (observe->stats().completed_reads>=segments && host.pending_reads()) {
                require(!transport.copies.empty(),"prefetch waited for later SSD blocks before uploading a ready block");
                require(transport.memory.empty(),"prefetch synchronously waited for H2D while SSD reads remained");
                overlapped=true;
            }
        };
        cache.finish_prefetch(individual);
        require(overlapped && !host.pending_reads() && transport.copies.empty(),
                "prefetch boundary did not complete its streamed read/upload work");
        require(cache.stats().uploads==host.prediction_plan().size(),"prefetch tail dropped predicted blocks");
        for (const auto & id:host.prediction_plan()) {
            solid::KvBlock expected;store.read(id.layer,id.head,id.block,expected);
            const auto slot=cache.find(id);
            require(slot && transport.memory.at(slot->slot)==expected.data,"streamed prefetch changed KV data");
        }
        cache.finish();host.finish();
    }
}
// 正式选块接管在途读取：不取消、不重读，也不再上传未选中的预测块。
void handoff_prediction_at_selection() {
    for (const auto layout:{solid::KvLayout::interleaved,solid::KvLayout::separate})
    for (const auto capacity:{1u,64u}) for (const bool completed_prefetch:{false,true})
    for (const bool individual:{false,true}) {
        const solid::KvGeometry g{2,2,2,1,16,64,layout};
        auto file=std::make_unique<File>();auto reader=std::make_unique<Reader>(file.get(),capacity);
        auto * observe=reader.get();reader->reverse=true;
        solid::FileKvStore store(g,std::move(file),32);fill(store,8);
        solid::Prefetcher host(store,{8,1,1,1},8,std::move(reader));
        Transport transport;transport.batch_uploads=true;
        solid::DeviceCache cache(host,g,2,transport);host.begin(0,8);
        if (completed_prefetch) cache.finish_prefetch(individual);
        else {host.poll(true);cache.prefetch_ready({},individual);}
        const std::vector<solid::HeadSelection> actual{{{0,2,6,7,8},{}},{{0,2,4,8},{}}};
        const auto cancels=observe->stats().cancel_requests;
        cache.handoff_prefetch();
        const auto deliver=[&](const std::vector<solid::SlotLease> & batch) {
            for (const auto & lease:batch) {
                const auto & selected=actual[lease.identity.head].positions;
                require(std::any_of(selected.begin(),selected.end(),[&](auto p) {
                    return p<8 && p/g.block_tokens==lease.identity.block;
                }),"handoff uploaded an unselected predicted block");
            }
            if (individual) for (const auto & lease:batch) cache.stage_ready_completion(lease);
            else cache.stage_ready_batch(batch,{});
        };
        const auto leases=host.resolve_history(0,8,actual,[&](const auto & ids) {cache.begin_stage(ids);},
            individual?solid::Prefetcher::ReadyBlock{[&](const auto & lease) {deliver({lease});}}:solid::Prefetcher::ReadyBlock{},
            {},false,individual?solid::Prefetcher::ReadyBatch{}:solid::Prefetcher::ReadyBatch{deliver},true,individual,true);
        cache.wait_transfers();
        require(observe->stats().cancel_requests==cancels,"handoff cancelled an SSD prefetch read");
        std::map<std::uint64_t,unsigned> reads;
        for (const auto & read:observe->submitted) require(++reads[read.offset]==1,"handoff reread an in-flight predicted KV block");
        for (const auto & lease:leases) {
            solid::KvBlock expected;store.read(0,lease.identity.head,lease.identity.block,expected);
            const auto device=cache.find(lease.identity);
            require(device && transport.memory.at(device->slot)==expected.data,"handoff changed selected KV payload");
            host.unpin(lease);
        }
        require(!cache.find({0,1,3,2}),"unselected prediction remained in GPU after handoff");
        // 下一层开始时，在途旧预测也只能等原回执后回收，不再发送取消。
        host.begin(1,8);host.wait_reads();
        require(observe->stats().cancel_requests==cancels,"next layer cancelled a handed-off SSD read");
        cache.finish();host.finish();
    }
}
int main() {
    try {
        slots(); prefix(); wrong_predictions(); read_error(solid::KvLayout::interleaved);
        read_error(solid::KvLayout::separate); capacity(); on_demand_only(); device(); deferred_device(); next_layer_read_during_attention(); batched_device(); fixed_upload_groups();
        for (const auto layout:{solid::KvLayout::separate,solid::KvLayout::interleaved}) for (const auto capacity:{1u,64u}) selected_first(layout,capacity);
        streaming(false); streaming(true);
        for (const auto layout:{solid::KvLayout::separate,solid::KvLayout::interleaved}) { completion_delivery(layout,false); completion_delivery(layout,true); }
        late_prediction_hit_remains_prefetch(); finish_prefetch_streams_tail(); handoff_prediction_at_selection();
        shared_prediction_admission(3); shared_prediction_admission(4);
        std::cout << "prefetch, correction, cancellation races, versions, host/device leases and stable slots passed\n";
        return 0;
    } catch (const std::exception & e) { std::cerr << e.what() << '\n'; return 1; }
}

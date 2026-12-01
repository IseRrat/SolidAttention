// 当前 token 的设备 KV 安装、历史前缀复用与槽位版本检查。
#include "prefetch_fakes.hpp"
#include <iostream>

using namespace test_prefetch;
namespace {
class CurrentTransport final:public solid::DeviceTransport {
public:
    struct Copy {
        std::uint32_t slot;
        const solid::KvBlock * host;
        const solid::Half * current=nullptr;
        std::uint32_t prefix=0,row=0,head=0;
        bool done=false;
    };
    explicit CurrentTransport(solid::KvGeometry g):g(g) {}
    std::optional<solid::DeviceMemory> current_memory() const override { return solid::DeviceMemory::host_emulator; }
    std::uint64_t upload(std::uint32_t slot,const solid::KvBlock & block) override {
        const auto id=next++; copies.emplace(id,Copy{slot,&block}); return id;
    }
    std::uint64_t upload_current(std::uint32_t slot,const solid::KvBlock * block,const solid::CurrentDeviceKv & source,std::uint32_t prefix) override {
        const auto id=next++;
        copies.emplace(id,Copy{slot,block,source.kv.data,prefix,static_cast<std::uint32_t>(source.position%g.block_tokens),block_head(slot)});
        if (fail_on && ++current_calls==fail_on) { drain(); copies.erase(id); throw std::runtime_error("injected queued device row copy"); }
        return id;
    }
    void write(Copy & copy) {
        if (copy.done) return;
        const auto width=2*g.cache_width();
        auto & output=memory[copy.slot]; output.resize(g.block_tokens*width,0);
        if (!copy.current) output=copy.host->data;
        else {
            for (auto row=copy.prefix;row<copy.row;++row) std::copy_n(copy.host->data.data()+row*width,width,output.data()+row*width);
            std::copy_n(copy.current+copy.head*width,width,output.data()+copy.row*width);
        }
        copy.done=true;
    }
    bool complete(std::uint64_t ticket,bool wait) override {
        auto it=copies.find(ticket); require(it!=copies.end(),"unknown current copy receipt");
        if (!wait && !it->second.done) return false;
        write(it->second); copies.erase(it); return true;
    }
    void drain() override { for (auto & item:copies) write(item.second); }
    std::uint64_t resident_bytes() const override { return 4096; }
    std::uint32_t block_head(std::uint32_t slot) const { return slot/slots; }
    solid::KvGeometry g;
    std::uint32_t slots=4,fail_on=0,current_calls=0;
    std::uint64_t next=1;
    std::map<std::uint64_t,Copy> copies;
    std::map<std::uint32_t,std::vector<solid::Half>> memory;
};
std::vector<solid::HeadSelection> all(const solid::KvGeometry & g,std::uint64_t p) {
    std::vector<solid::HeadSelection> result(g.heads);
    for (auto & head:result) for (std::uint64_t i=0;i<=p;++i) { head.positions.push_back(i); if (i%g.block_tokens==0) head.blocks.push_back(i/g.block_tokens); }
    return result;
}
template<class F> void rejects(F work) { bool failed=false; try { work(); } catch (const std::exception &) { failed=true; } require(failed,"invalid current device operation accepted"); }
void verify_current(solid::KvStore & store,solid::DeviceCache & cache,CurrentTransport & transport,std::uint64_t p,std::uint32_t layer=0) {
    for (std::uint32_t h=0;h<store.geometry().heads;++h) for (std::uint64_t b=0;b<=p/store.geometry().block_tokens;++b) {
        solid::KvBlock expected; store.read(layer,h,b,expected);
        const auto lease=cache.find({layer,h,b,expected.version}); require(lease.has_value(),"formal bank block missing");
        const auto & actual=transport.memory.at(lease->slot);
        require(std::equal(expected.data.begin(),expected.data.begin()+expected.valid_tokens*2*expected.dimension,actual.begin()),"device row/prefix payload differs from store");
    }
}
void prefix_and_gap() {
    const solid::KvGeometry g{1,2,3,4,24,64,solid::KvLayout::interleaved};
    const solid::SparseBudget budget{12,1,3,1};
    solid::MemoryKvStore store(g); fill(store,3);
    solid::Prefetcher host(store,budget,4,std::make_unique<Reader>());
    CurrentTransport transport(g); solid::DeviceCache cache(host,g,6,transport);
    host.begin(0,3); cache.prefetch_ready(); cache.wait_transfers();
    const auto old=cache.find({0,0,0,3}); require(old.has_value(),"predicted tail prefix missing");
    cache.begin_stage({},solid::CurrentBlock{0,3}); require(cache.find({0,0,0,3}).has_value(),"early history stage retired the current prefix");
    auto kv=token(g,0,3); store.append_interleaved(0,3,kv);
    auto selection=all(g,3); auto leases=host.resolve(0,3,selection);
    const solid::CurrentDeviceKv source{0,3,{kv.data(),kv.size(),solid::DeviceMemory::host_emulator}};
    auto bad=source; bad.kv.memory=solid::DeviceMemory::cuda;
    rejects([&] { (void) cache.prepare(leases,selection,true,&bad); });
    const auto mask=cache.prepare(leases,selection,true,&source);
    const auto latest=cache.find({0,0,0,4});
    require(latest && latest->slot==old->slot && latest->generation==old->generation+1 && !cache.find(old->identity),"tail refresh did not advance its existing slot generation");
    require(!transport.copies.empty(),"device source lease was completed too early");
    for (const auto & lease:leases) host.unpin(lease);
    rejects([&] { cache.attention_complete(cache.attention_epoch()); });
    rejects([&] { cache.begin_stage({}); });
    cache.wait_transfers(); verify_current(store,cache,transport,3);
    std::fill(kv.begin(),kv.end(),solid::Half{0x7e00});
    require(mask.size()==cache.tokens_per_head()*6ull,"current device mask shape");
    require(cache.stats().refreshed_tails==2 && cache.stats().current_host_bytes==0 && cache.stats().retained_prefix_bytes==2*3*12,
        "retained tail prefix transferred historical bytes again");
    cache.attention_complete(cache.attention_epoch());
    kv=token(g,0,4); host.begin(0,4); store.append_interleaved(0,4,kv);
    selection=all(g,4); leases=host.resolve(0,4,selection);
    const solid::CurrentDeviceKv fresh{0,4,{kv.data(),kv.size(),solid::DeviceMemory::host_emulator}};
    (void) cache.prepare(leases,selection,false,&fresh); for (const auto & lease:leases) host.unpin(lease);
    verify_current(store,cache,transport,4); cache.attention_complete(cache.attention_epoch());
    // Leave one older device row, then skip an update. Only the gap is H2D.
    store.append_interleaved(0,5,token(g,0,5)); host.begin(0,6);
    cache.begin_stage({{0,0,0,4},{0,1,0,4}},solid::CurrentBlock{0,6});
    kv=token(g,0,6); store.append_interleaved(0,6,kv); selection=all(g,6); leases=host.resolve(0,6,selection);
    const solid::CurrentDeviceKv gap{0,6,{kv.data(),kv.size(),solid::DeviceMemory::host_emulator}};
    (void) cache.prepare(leases,selection,true,&gap); for (const auto & lease:leases) host.unpin(lease);
    cache.wait_transfers(); verify_current(store,cache,transport,6); cache.attention_complete(cache.attention_epoch());
    const auto stats=cache.stats();
    require(stats.current_device_rows==6 && stats.current_device_bytes==6*12 && stats.current_host_bytes==2*12 &&
        stats.refreshed_tails==4 && stats.retained_prefix_bytes==2*4*12,"current/gap transfer counters");
    cache.finish(); host.finish(); require(transport.copies.empty(),"current row source remained live");
}
void cold_and_failure(bool fail) {
    const solid::KvGeometry g{1,2,3,4,24,64,solid::KvLayout::interleaved}; const solid::SparseBudget budget{12,1,3,1};
    solid::MemoryKvStore store(g); fill(store,7); solid::Prefetcher host(store,budget,4,std::make_unique<Reader>());
    CurrentTransport transport(g); transport.fail_on=fail?2:0; solid::DeviceCache cache(host,g,6,transport);
    host.begin(0,7); auto kv=token(g,0,7); store.append_interleaved(0,7,kv);
    auto selection=all(g,7); auto leases=host.resolve(0,7,selection);
    const solid::CurrentDeviceKv current{0,7,{kv.data(),kv.size(),solid::DeviceMemory::host_emulator}};
    if (fail) {
        rejects([&] { (void) cache.prepare(leases,selection,true,&current); });
        for (const auto & lease:leases) host.unpin(lease); cache.wait_transfers();
        require(!cache.attention_pending(),"failed row transfer armed attention");
    } else {
        (void) cache.prepare(leases,selection,true,&current); for (const auto & lease:leases) host.unpin(lease);
        cache.wait_transfers(); verify_current(store,cache,transport,7); cache.attention_complete(cache.attention_epoch());
        require(cache.stats().current_host_bytes==2*3*12 && cache.stats().retained_prefix_bytes==0,"cold tail copied the current row from host");
    }
    cache.finish(); host.finish(); require(transport.copies.empty(),"copy failure leaked source leases");
}
void cross_layer() {
    const solid::KvGeometry g{2,2,3,4,24,64,solid::KvLayout::interleaved}; const solid::SparseBudget budget{12,1,3,1};
    solid::MemoryKvStore store(g); fill(store,3); solid::Prefetcher host(store,budget,4,std::make_unique<Reader>());
    CurrentTransport transport(g); solid::DeviceCache cache(host,g,6,transport);
    host.begin(0,3); cache.prefetch_ready(); cache.wait_transfers();
    require(cache.find({0,0,0,3}).has_value(),"cross-layer prefix was not seeded");
    host.begin(1,3); cache.begin_stage({},solid::CurrentBlock{1,3});
    auto kv=token(g,1,3); store.append_interleaved(1,3,kv); const auto selected=all(g,3); auto leases=host.resolve(1,3,selected);
    const solid::CurrentDeviceKv current{1,3,{kv.data(),kv.size(),solid::DeviceMemory::host_emulator}};
    auto wrong=current; wrong.layer=0;
    rejects([&] { (void) cache.prepare(leases,selected,true,&wrong); });
    (void) cache.prepare(leases,selected,true,&current); for (const auto & lease:leases) host.unpin(lease);
    cache.wait_transfers(); verify_current(store,cache,transport,3,1); cache.attention_complete(cache.attention_epoch());
    require(cache.stats().refreshed_tails==0 && cache.stats().retained_prefix_bytes==0 && cache.stats().current_host_bytes==2*3*12,
        "a different layer supplied the current block prefix");
    cache.finish(); host.finish();
}
void packed_heads(std::uint32_t heads,bool compact=false) {
    solid::KvGeometry g{1,heads,128,32,64,4096,solid::KvLayout::interleaved};
    g.head_interleaved = true;
    const auto width = 2 * g.heads * g.dimension;
    const auto block_bytes = 32 * width * sizeof(solid::Half);
    auto file = std::make_unique<File>();
    const auto * backing = file.get();
    auto reader = std::make_unique<Reader>(file.get(), 64);
    const auto * observe = reader.get();
    solid::FileKvStore store(g, std::move(file));
    fill(store, 32);
    for (std::uint32_t p = 0; p < 32; ++p) {
        const auto expected = token(g, 0, p);
        const auto * start = backing->bytes.data() + g.block_offset(0, 0, 0) + p * width * sizeof(solid::Half);
        require(std::memcmp(start, expected.data(), width * sizeof(solid::Half)) == 0, "SSD KV is not token-major");
    }
    solid::Prefetcher host(store, {64,32,16,1,true}, 4, std::move(reader));
    CurrentTransport transport(g);
    solid::DeviceCache cache(host, g, 8, transport);
    for (std::uint64_t p : {32, 33}) {
        host.begin(0, p);
        auto selection = all(g, p);
        const auto leases = host.resolve_history(0, p, selection);
        const auto kv = token(g, 0, p);
        const solid::CurrentDeviceKv current{0,p,{kv.data(),kv.size(),solid::DeviceMemory::host_emulator},true};
        std::vector<std::int32_t> plan;
        const auto mask = cache.prepare(leases, selection, true, &current, false, 16,compact?&plan:nullptr,64);
        for (const auto & lease : leases) host.unpin(lease);
        cache.wait_transfers();
        const auto history = cache.find({0,0,0,32});
        const auto tail = cache.find({0,0,1,p-31});
        require(history && tail, "packed block or tail missing in device bank");
        const auto & first_block = transport.memory.at(history->slot);
        require(std::memcmp(first_block.data(), backing->bytes.data() + g.block_offset(0, 0, 0), block_bytes) == 0,
            "packed upload changed head or token order");
        for (std::uint64_t t = 32; t <= p; ++t) {
            const auto expected = token(g, 0, t);
            const auto & actual = transport.memory.at(tail->slot);
            require(std::equal(expected.begin(), expected.end(), actual.begin() + (t-32)*width),
                "packed current row or its tail prefix changed");
        }
        if (compact) {
            require(mask.empty() && plan.size()==66*heads,"compact plan retained a dense host mask");
            for(std::uint32_t h=0;h<heads;++h) {
                const auto * rows=plan.data()+h*66;
                require(rows[64]==16 && rows[65]==p+1-16,"compact plan valid counts");
                for(std::uint64_t t=0;t<=p;++t) {
                    const auto device=t<32?history:tail;
                    const auto rank=p-t<16 ? 15-(p-t) : 16+t;
                    require(rows[rank]==device->slot*32+t%32,"compact plan changed chronological row order");
                }
            }
        } else for (std::uint32_t q = 0; q < 8; ++q) {
            const auto row = tail->slot * g.block_tokens + p%g.block_tokens;
            require(mask[q*cache.tokens_per_head() + row] == 0, "packed slot not shared by every query head");
        }
        require(cache.attention_complete(cache.attention_epoch()), "packed attention lease not released");
        store.append_interleaved(0, p, kv);
    }
    require(observe->submitted.size() == 1 && observe->submitted.front().bytes == block_bytes,
        "32 tokens must use one full SSD read across every KV head");
    require(cache.stats().uploads == 3 && cache.stats().upload_bytes == block_bytes,
        "32 tokens must use one full historical upload across every KV head");
    std::vector<solid::Half> prefill_rows(3 * width);
    store.read_head_rows(0, 31, 3, prefill_rows.data());
    for (std::uint32_t p = 31; p < 34; ++p) {
        const auto expected = token(g, 0, p);
        require(std::equal(expected.begin(), expected.end(), prefill_rows.begin() + (p-31)*width),
            "prefill packed read changed the KV order across the committed and dirty ranges");
    }
    cache.finish();
    host.finish();
}
}
int main() {
    try { prefix_and_gap(); cold_and_failure(false); cold_and_failure(true); cross_layer(); packed_heads(4); packed_heads(2); packed_heads(4,true); packed_heads(2,true);
        std::cout<<"current device rows, prefix generations, partial gaps and delayed copy ownership passed\n"; return 0; }
    catch (const std::exception & error) { std::cerr<<error.what()<<'\n'; return 1; }
}

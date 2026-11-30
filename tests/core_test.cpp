// 基础 KV 存储、稀疏 attention 和会话行为检查。
#include "solid/attention.hpp"
#include "solid/session.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#ifdef __linux__
#include <sys/stat.h>
#endif

namespace {
void require(bool value, const char * message) { if (!value) throw std::runtime_error(message); }
template<class Function> void rejects(Function operation) {
    bool rejected = false;
    try { operation(); } catch (const std::exception &) { rejected = true; }
    require(rejected, "expected failure was accepted");
}
class TestFile final : public solid::RandomAccessFile {
public:
    std::vector<unsigned char> bytes;
    std::size_t max_transfer = 7;
    bool fail_reads = false;
    bool fail_writes = false;
    bool eof = false;
    std::size_t read_at(void * destination, std::size_t count, std::uint64_t offset) override {
        if (fail_reads) throw std::runtime_error("injected read failure");
        if (eof || offset >= bytes.size()) return 0;
        count = std::min({count, max_transfer, bytes.size() - static_cast<std::size_t>(offset)});
        std::memcpy(destination, bytes.data() + offset, count);
        return count;
    }
    std::size_t write_at(const void * source, std::size_t count, std::uint64_t offset) override {
        if (fail_writes) throw std::runtime_error("injected write failure");
        count = std::min(count, max_transfer);
        if (offset + count > bytes.size()) throw std::runtime_error("test file boundary");
        std::memcpy(bytes.data() + offset, source, count);
        return count;
    }
    void resize(std::uint64_t size) override { bytes.resize(static_cast<std::size_t>(size)); }
};
void halves() {
    for (std::uint32_t value = 0; value < 65536; ++value) {
        if ((value & 0x7c00) == 0x7c00 && (value & 1023)) continue;
        require(solid::to_half(solid::from_half(static_cast<solid::Half>(value))) == value, "half round trip");
    }
    require(solid::to_half(std::ldexp(1.0f, -25)) == 0, "subnormal midpoint must round to even");
    require(solid::to_half(std::nextafter(std::ldexp(1.0f, -25), 1.0f)) == 1, "subnormal rounding above midpoint");
    require(solid::to_half(1.00048828125f) == 0x3c00, "normal midpoint rounding");
    require(solid::to_half(1.00146484375f) == 0x3c02, "normal even rounding");
}
void store_layout(solid::KvLayout layout) {
    solid::KvGeometry geometry{2, 2, 3, 4, 13, 64, layout};
    auto raw = std::make_unique<TestFile>();
    auto * inspect = raw.get();
    solid::FileKvStore disk(geometry, std::move(raw), 72);
    solid::MemoryKvStore memory(geometry);
    const auto allocation = disk.resident_bytes();
    for (std::uint32_t p = 0; p < 13; ++p) {
        for (std::uint32_t layer = 0; layer < 2; ++layer) {
            std::vector<solid::Half> keys(6), values(6);
            for (std::size_t d = 0; d < 6; ++d) {
                keys[d] = solid::to_half(static_cast<float>(layer * 100 + p * 6 + d));
                values[d] = solid::to_half(-solid::from_half(keys[d]) - 1);
            }
            disk.append(layer, p, keys, values);
            memory.append(layer, p, keys, values);
            for (std::uint32_t head = 0; head < 2; ++head) for (std::uint32_t block = 0; block <= p / 4; ++block) {
                solid::KvBlock actual, expected;
                disk.read(layer, head, block, actual);
                memory.read(layer, head, block, expected);
                require(actual.data == expected.data &&
                        actual.valid_tokens == expected.valid_tokens && actual.version == expected.version,
                        "dirty or committed block differs from memory oracle");
            }
        }
        require(disk.resident_bytes() == allocation, "SSD resident allocation grew with context length");
    }
    disk.flush();
    solid::KvBlock tail;
    disk.read(1, 1, 3, tail);
    require(tail.valid_tokens == 1 && tail.key(1)[0] == 0, "invalid tail padding");
    require(disk.io_stats().read_requests > 0 && disk.io_stats().write_requests > 0, "missing I/O counters");
    require(std::memcmp(inspect->bytes.data(), "SOLIDKV1", 8) == 0, "file format header");
    rejects([&] { disk.append(0, 13, std::vector<solid::Half>(6), std::vector<solid::Half>(6)); });
    inspect->eof = true;
    rejects([&] { disk.read(0, 0, 0, tail); });
    require(disk.failed(), "short read must poison the session");
    rejects([&] { disk.read(1, 0, 1, tail); });
}
void write_failure() {
    auto raw = std::make_unique<TestFile>();
    auto * inspect = raw.get();
    solid::FileKvStore disk({1, 1, 1, 2, 4, 64}, std::move(raw), 4);
    disk.append(0, 0, {solid::to_half(1)}, {solid::to_half(2)});
    inspect->fail_writes = true;
    rejects([&] { disk.flush(); });
    rejects([&] { disk.append(0, 1, {0}, {0}); });
}
void native_file() {
    const auto path = std::filesystem::temp_directory_path() /
        ("solid-kv-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    {
        solid::FileKvStore disk({1, 1, 1, 2, 4, 64}, solid::create_session_file(path, true), 4);
        disk.append(0, 0, {solid::to_half(3)}, {solid::to_half(7)});
        disk.append(0, 1, {solid::to_half(4)}, {solid::to_half(8)});
        disk.flush();
        solid::KvBlock block;
        disk.read(0, 0, 0, block);
        require(solid::from_half(block.value(1)[0]) == 8, "native file round trip");
        rejects([&] { (void) solid::create_session_file(path, true); });
        require(std::filesystem::exists(path), "existing session file was removed");
    }
    require(!std::filesystem::exists(path), "session cleanup");
}
// 同一磁盘区段切换容量/布局，检查逻辑 KV 重置与 O_DIRECT 新数据读取。
void native_file_reuse() {
    const auto path = std::filesystem::temp_directory_path() /
        ("solid-kv-reuse-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    const solid::KvGeometry large{1, 1, 128, 32, 4096, 4096, solid::KvLayout::separate, true};
    {
        solid::FileKvStore disk(large, solid::create_session_file(path, false, true), 2048);
        disk.append(0, 0, std::vector<solid::Half>(128, solid::to_half(3)),
                          std::vector<solid::Half>(128, solid::to_half(7)));
        disk.flush();
        rejects([&] { (void)solid::create_session_file(path, false, true); });
    }
    const auto allocated = std::filesystem::file_size(path);
#ifdef __linux__
    struct stat before{};
    require(::stat(path.c_str(), &before) == 0 && static_cast<std::uint64_t>(before.st_blocks) * 512 >= allocated,
            "KV file space was not preallocated");
#endif
    for (const auto layout : {solid::KvLayout::interleaved, solid::KvLayout::separate}) {
        auto small = large; small.capacity_tokens = 64; small.layout = layout; small.contiguous_planes = layout == solid::KvLayout::separate;
        solid::FileKvStore disk(small, solid::create_session_file(path, false, true), 2048);
        require(disk.length(0) == 0, "reused session retained logical KV");
        solid::KvBlock block;
        rejects([&] { disk.read(0, 0, 0, block); });
        disk.append(0, 0, std::vector<solid::Half>(128, solid::to_half(9)),
                          std::vector<solid::Half>(128, solid::to_half(11)));
        disk.flush();
#ifdef __linux__
        disk.enable_direct_reads();
        struct stat after{};
        require(::stat(path.c_str(), &after) == 0 && after.st_ino == before.st_ino && after.st_size == before.st_size &&
                after.st_blocks >= before.st_blocks, "reuse changed or shrank the allocated file");
#endif
        disk.read(0, 0, 0, block);
        require(solid::from_half(block.key(0)[0]) == 9 && solid::from_half(block.value(0)[0]) == 11,
                "reused KV file returned previous session data");
        require(std::filesystem::file_size(path) == allocated, "reuse released the larger file capacity");
    }
    std::filesystem::remove(path);
}
// 固定磁盘跨度时，逻辑容量继续限制位置；两种文件布局的层/头偏移保持一致。
void file_capacity_geometry() {
    for (const auto layout : {solid::KvLayout::separate, solid::KvLayout::interleaved}) {
        solid::KvGeometry small{2, 2, 128, 32, 64, 4096, layout, layout == solid::KvLayout::separate};
        small.file_capacity_tokens = 4096;
        auto large = small; large.capacity_tokens = 4096;
        small.validate(); large.validate();
        require(small.file_bytes() == large.file_bytes() && small.value_offset() == large.value_offset(), "fixed file capacity size");
        for (std::uint32_t layer=0;layer<2;++layer) for (std::uint32_t head=0;head<2;++head) {
            require(small.block_offset(layer,head,1) == large.block_offset(layer,head,1), "fixed file layer/head offset");
        }
        rejects([&] { (void)small.block_offset(0,0,2); });
        solid::MemoryKvStore memory(small);
        const auto resident = memory.resident_bytes();
        small.file_capacity_tokens = 64;
        solid::MemoryKvStore compact(small);
        require(resident == compact.resident_bytes(), "disk reservation changed logical KV memory size");
        auto raw=std::make_unique<TestFile>();
        small.file_capacity_tokens=4096;
        solid::FileKvStore disk(small,std::move(raw),2048);
        std::vector<solid::Half> keys(256,solid::to_half(5)),values(256,solid::to_half(13));
        disk.append(1,0,keys,values);disk.flush();
        solid::KvBlock block;disk.read(1,1,0,block);
        require(solid::from_half(block.key(0)[0])==5 && solid::from_half(block.value(0)[0])==13, "fixed-stride KV round trip");
    }
}
void attention_and_selection() {
    solid::KvGeometry geometry{1, 2, 1, 2, 16, 64};
    solid::SparseBudget budget{4, 1, 1, 1};
    solid::RepresentativeIndex representatives(geometry, 4, budget);
    solid::MemoryKvStore memory(geometry);
    solid::FileKvStore disk(geometry, std::make_unique<TestFile>(), 16);
    for (std::uint64_t p = 0; p < 10; ++p) {
        const std::vector<solid::Half> keys(2, solid::to_half(static_cast<float>(p + 1)));
        const std::vector<solid::Half> values{solid::to_half(static_cast<float>(p)), solid::to_half(static_cast<float>(p * p))};
        representatives.observe(0, p, {1, 1, 1, 1}, keys);
        memory.append(0, p, keys, values);
        disk.append(0, p, keys, values);
        if (p == 1) require(!representatives.ready(0, 0), "representative finalized too early");
        if (p == 2) require(representatives.ready(0, 0), "representative not finalized after full window");
    }
    const std::vector<float> query{1, 1, -1, -1};
    auto selection = solid::select_blocks(geometry, budget, representatives, 0, 9, query);
    require(selection[0].positions == std::vector<std::uint64_t>({0, 6, 7, 9}), "positive head ranking");
    require(selection[1].positions == std::vector<std::uint64_t>({0, 1, 2, 9}), "negative head ranking or token budget");
    require(representatives.representative_positions(0, 0, 0) == std::vector<std::uint64_t>{1}, "representative score ordering");
    const auto sparse_memory = solid::streamed_attention(memory, 0, 9, 4, query, 1, &selection);
    const auto sparse_disk = solid::streamed_attention(disk, 0, 9, 4, query, 1, &selection);
    require(sparse_memory == sparse_disk, "memory and SSD sparse attention differ");
    const auto dense = solid::streamed_attention(disk, 0, 5, 4, query, 1);
    for (std::size_t h = 0; h < 4; ++h) {
        long double sum = 0, weighted = 0;
        for (int p = 0; p <= 5; ++p) {
            const auto weight = std::exp(static_cast<long double>(query[h]) * (p + 1));
            sum += weight;
            weighted += weight * (h < 2 ? p : p * p);
        }
        require(std::abs(dense[h] - static_cast<float>(weighted / sum)) < 1e-5f, "causal online softmax differs from independent dense oracle");
    }
    selection[0].positions.push_back(10);
    rejects([&] { (void) solid::streamed_attention(memory, 0, 9, 4, query, 1, &selection); });
    rejects([&] { (void) solid::select_blocks(geometry, budget, representatives, 0, 9,
                 {std::numeric_limits<float>::quiet_NaN(), 1, 1, 1}); });
}
void session_batching() {
    solid::KvGeometry geometry{1, 1, 2, 2, 16, 64};
    solid::SparseBudget budget{4, 1, 1, 1};
    solid::AttentionSession whole(std::make_unique<solid::MemoryKvStore>(geometry), 2, budget, true, 3);
    solid::AttentionSession split(std::make_unique<solid::FileKvStore>(geometry, std::make_unique<TestFile>(), 16), 2, budget, true, 3);
    std::vector<float> q, k, v;
    for (int p = 0; p < 8; ++p) {
        q.insert(q.end(), {1, 0.5f, -0.5f, 1});
        k.insert(k.end(), {p * 0.25f, 1});
        v.insert(v.end(), {static_cast<float>(p), -static_cast<float>(p)});
    }
    const auto expected = whole.process(0, 0, 8, q, k, v, 0.5f);
    std::vector<float> actual;
    for (int first = 0; first < 8; first += 2) {
        const auto batch = split.process(0, first, 2, {q.begin() + first * 4, q.begin() + (first + 2) * 4},
            {k.begin() + first * 2, k.begin() + (first + 2) * 2}, {v.begin() + first * 2, v.begin() + (first + 2) * 2}, 0.5f);
        actual.insert(actual.end(), batch.begin(), batch.end());
    }
    split.flush();
    require(actual == expected, "microbatch partition changes attention or selection");
    require(split.stats().attention_queries == 8 && split.stats().io.write_bytes > 0, "session counters");
}
void selection_replay() {
    const auto root = std::filesystem::temp_directory_path() / ("solid-replay-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directory(root);
    const auto trace = root / "selection.jsonl";
    const auto output = root / "copy.jsonl";
    solid::KvGeometry separate{1, 1, 2, 2, 16, 64}, interleaved = separate;
    interleaved.layout = solid::KvLayout::interleaved;
    solid::SparseBudget budget{4, 1, 1, 1};
    std::vector<float> q, k, v, kv;
    for (int p = 0; p < 8; ++p) {
        q.insert(q.end(), {1, 0.5f, -0.5f, 1});
        k.insert(k.end(), {p * 0.25f, 1});
        v.insert(v.end(), {static_cast<float>(p), -static_cast<float>(p)});
        kv.insert(kv.end(), {p * 0.25f, 1, static_cast<float>(p), -static_cast<float>(p)});
    }
    {
        solid::AttentionSession source(std::make_unique<solid::MemoryKvStore>(separate), 2, budget, true, 3, trace);
        const auto expected = source.process(0, 0, 8, q, k, v, 0.5f);
        source.finish();
        solid::AttentionSession replay(std::make_unique<solid::FileKvStore>(interleaved, std::make_unique<TestFile>(), 16), 2, budget, true, 3, output, trace);
        const auto actual = replay.process(0, 0, 8, q, kv, {}, 0.5f, true);
        replay.finish();
        require(expected == actual, "fixed-selection interleaved replay changed attention");
        std::ifstream a(trace), b(output);
        require(std::string(std::istreambuf_iterator<char>(a), {}) == std::string(std::istreambuf_iterator<char>(b), {}), "selection replay changed trace");
    }
    const auto invalid = root / "invalid.jsonl";
    for (const std::string line : {
            "{\"layer\":0,\"position\":3,\"kv_head\":1,\"ranges\":[[0,4]]}",
            "{\"layer\":0,\"position\":3,\"kv_head\":0,\"ranges\":[[0,1],[4,1]]}",
            "{\"layer\":0,\"position\":3,\"kv_head\":0,\"ranges\":[[0,3],[2,2]]}",
            "{\"layer\":0,\"position\":3,\"kv_head\":0,\"ranges\":[[0,2]]}",
            ""}) {
        std::ofstream(invalid) << line << '\n';
        solid::AttentionSession replay(std::make_unique<solid::MemoryKvStore>(interleaved), 2, budget, true, 3, {}, invalid);
        rejects([&] { (void) replay.process(0, 0, 8, q, k, v, 0.5f); });
    }
    {
        solid::AttentionSession replay(std::make_unique<solid::MemoryKvStore>(interleaved), 2, budget, true, 3, {}, trace);
        (void) replay.process(0, 0, 3, {q.begin(), q.begin() + 12}, {k.begin(), k.begin() + 6}, {v.begin(), v.begin() + 6}, 0.5f);
        rejects([&] { replay.finish(); });
    }
    std::filesystem::remove_all(root);
}
}
int main() {
    try {
        halves();
        store_layout(solid::KvLayout::separate);
        store_layout(solid::KvLayout::interleaved);
        write_failure();
        native_file();
        native_file_reuse();
        file_capacity_geometry();
        attention_and_selection();
        session_batching();
        selection_replay();
        auto overflow = solid::KvGeometry{0xffffffff, 0xffffffff, 0xffffffff, 32, 0xffffffff, 4096};
        rejects([&] { overflow.validate(); });
        std::cout << "KV, I/O, representative and attention checks passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

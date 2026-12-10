// KV separate/interleaved 布局、文件偏移和数据还原检查。
#include "solid/kv_store.hpp"
#include <algorithm>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
void require(bool condition, const char * message) { if (!condition) throw std::runtime_error(message); }
class File final : public solid::RandomAccessFile {
public:
    std::vector<unsigned char> bytes;
    std::size_t read_at(void * data, std::size_t size, std::uint64_t offset) override {
        if (offset + size > bytes.size()) throw std::runtime_error("read boundary");
        std::memcpy(data, bytes.data() + offset, size);
        return size;
    }
    std::size_t write_at(const void * data, std::size_t size, std::uint64_t offset) override {
        if (offset + size > bytes.size()) throw std::runtime_error("write boundary");
        std::memcpy(bytes.data() + offset, data, size);
        return size;
    }
    void resize(std::uint64_t size) override { bytes.resize(size); }
};
solid::IoStats run(solid::KvLayout layout) {
    solid::KvGeometry geometry{2, 2, 128, 3, 11, 4096, layout};
    auto file = std::make_unique<File>();
    auto * raw = file.get();
    solid::FileKvStore store(geometry, std::move(file), 2048); // two whole tokens
    for (std::uint64_t p = 0; p < 10; ++p) for (std::uint32_t layer = 0; layer < 2; ++layer) {
        std::vector<solid::Half> kv(512);
        for (std::size_t i = 0; i < kv.size(); ++i) kv[i] = solid::to_half(static_cast<float>(p * 0.5 + layer + i * 0.01));
        store.append_interleaved(layer, p, kv);
    }
    store.flush();
    const auto before = store.io_stats();
    for (std::uint32_t layer = 0; layer < 2; ++layer) for (std::uint32_t head = 0; head < 2; ++head) for (std::uint64_t id = 0; id < 4; ++id) {
        solid::KvBlock block;
        store.read(layer, head, id, block);
        require(block.layout == layout, "reader changed physical block layout");
        const auto offset = geometry.block_offset(layer, head, id);
        for (std::uint32_t row = 0; row < block.valid_tokens; ++row) for (std::uint32_t d = 0; d < 128; ++d) {
            const auto p = id * 3 + row;
            require(block.key(row)[d] == solid::to_half(static_cast<float>(p * 0.5 + layer + (head * 256 + d) * 0.01)), "key row identity");
            require(block.value(row)[d] == solid::to_half(static_cast<float>(p * 0.5 + layer + (head * 256 + 128 + d) * 0.01)), "value row identity");
            if (layout == solid::KvLayout::interleaved) {
                require(std::memcmp(block.key(row), raw->bytes.data() + offset + row * 512, 512) == 0, "interleaved payload was reordered on read");
            }
        }
        for (auto row = block.valid_tokens; row < 3; ++row) for (int d = 0; d < 128; ++d) {
            require(block.key(row)[d] == 0 && block.value(row)[d] == 0, "tail padding");
        }
    }
    auto delta = store.io_stats();
    delta.read_requests -= before.read_requests;
    delta.read_bytes -= before.read_bytes;
    return delta;
}

void contiguous_plane_reads() {
    const solid::KvGeometry g{1, 2, 4, 3, 13, 64, solid::KvLayout::separate, true};
    auto file = std::make_unique<File>();
    const auto * raw = file.get();
    solid::FileKvStore store(g, std::move(file), 4 * 2 * 2 * 4 * sizeof(solid::Half));
    constexpr std::size_t width = 4;
    for (std::uint64_t p = 0; p < 11; ++p) {
        std::vector<solid::Half> kv(16);
        for (std::size_t i = 0; i < kv.size(); ++i) kv[i] = static_cast<solid::Half>(p * 16 + i);
        store.append_interleaved(0, p, kv);
    }
    const auto k_offset = g.block_offset(0, 0, 0);
    const auto v_offset = k_offset + g.value_offset();
    for (std::size_t token = 0; token < 8; ++token) {
        for (std::size_t head = 0; head < 2; ++head) for (std::size_t d = 0; d < width; ++d) {
            const auto index = (token * 2 * width + head * width + d) * sizeof(solid::Half);
            solid::Half k = 0, v = 0;
            std::memcpy(&k, raw->bytes.data() + k_offset + index, sizeof k);
            std::memcpy(&v, raw->bytes.data() + v_offset + index, sizeof v);
            require(k == token * 16 + head * 8 + d && v == k + width, "file must store complete token rows in separate K/V planes");
        }
    }
    std::vector<solid::Half> all_keys(80), all_values(80);
    const auto range_before = store.io_stats();
    store.read_separate_rows(0, {{1, 10, all_keys.data(), all_values.data()}}, nullptr, 2);
    require(store.io_stats().read_requests - range_before.read_requests == 2, "entire token range must use one read per plane");
    require(all_keys[79] == 171 && all_values[79] == 175, "full width read lost the dirty suffix");

    // Rows 1–7 are committed. Rows 8–10 still live in the write buffer.
    std::vector<solid::Half> keys(40), values(40), interleaved(80), scratch;
    const auto before = store.io_stats();
    store.read_rows(0, 1, 1, 10, keys.data(), values.data(), scratch);
    require(store.io_stats().read_requests - before.read_requests == 2, "one read per committed plane");
    require(store.io_stats().read_bytes - before.read_bytes == 7 * 2 * g.token_width() * sizeof(solid::Half), "dirty rows were read from disk");
    store.read_rows(0, 1, 1, 10, interleaved.data(), nullptr, scratch);
    for (std::size_t p = 0; p < 10; ++p) for (std::size_t d = 0; d < width; ++d) {
        const auto k = (p + 1) * 16 + 8 + d;
        require(keys[p * width + d] == k && values[p * width + d] == k + width, "contiguous plane row identity");
        require(interleaved[p * 2 * width + d] == k && interleaved[(p * 2 + 1) * width + d] == k + width,
                "prefill tile row identity");
    }
    solid::KvBlock block;
    store.read(0, 1, 2, block);
    require(block.key(2)[0] == keys[7 * width], "block and range views disagree at dirty boundary");
}
// 共享整头交织缓冲：完整 SSD 覆盖、SSD/写缓冲混合尾块及 prefix 延伸。
void shared_packed_reads() {
    solid::KvGeometry g{1,2,3,4,12,64,solid::KvLayout::interleaved};g.head_interleaved=true;
    auto file=std::make_unique<File>();auto * backing=file.get();
    constexpr std::size_t width=12;
    solid::FileKvStore store(g,std::move(file),3*width*sizeof(solid::Half));
    const auto token=[](std::uint64_t p) { std::vector<solid::Half> v(width);
        for(std::size_t d=0;d<width;++d) v[d]=static_cast<solid::Half>(100+p*width+d);return v; };
    for(std::uint64_t p=0;p<7;++p) store.append_interleaved(0,p,token(p));
    auto memory=std::make_shared<std::vector<solid::Half>>(4*width,solid::Half{0x7fff});
    solid::KvBlock block;block.bind_shared(memory->data(),memory->size(),memory);
    for(std::uint64_t b=0;b<2;++b) {
        std::fill(memory->begin(),memory->end(),solid::Half{0x7fff});
        const auto reads=store.plan_read(0,0,b,block);
        require(reads.size()==1 && reads.front().bytes==(b?2:4)*width*sizeof(solid::Half),"packed read coverage changed");
        // SSD 负责写的范围不应额外经过 CPU 清零；未用尾部仍必须为零。
        for(std::size_t i=0;i<reads.front().bytes/sizeof(solid::Half);++i)
            require((*memory)[i]==0x7fff,"CPU cleared bytes that the SSD will replace");
        for(const auto & read:reads) backing->read_at(reinterpret_cast<unsigned char *>(memory->data())+read.buffer_offset,read.bytes,read.file_offset);
        for(std::uint32_t t=0;t<block.valid_tokens;++t) {
            const auto expected=token(b*4+t);
            require(std::equal(expected.begin(),expected.end(),memory->begin()+t*width),"packed committed/dirty row mismatch");
        }
        for(std::size_t i=block.valid_tokens*width;i<memory->size();++i) require((*memory)[i]==0,"packed padding contains a stale row");
    }
    store.append_interleaved(0,7,token(7));
    require(store.plan_read(0,0,1,block,3).empty(),"dirty prefix extension unexpectedly read SSD");
    for(std::uint32_t t=0;t<4;++t) { const auto expected=token(4+t);
        require(std::equal(expected.begin(),expected.end(),memory->begin()+t*width),"prefix extension damaged existing KV"); }
}
// 两种布局都按整头读块，只让 K/V 的交织改变请求数量。
void grouped_layout_pair() {
    for (const auto heads:{4u,8u}) {
        std::uint64_t bytes=0;
        for (const auto layout:{solid::KvLayout::interleaved,solid::KvLayout::separate}) {
            solid::KvGeometry g{1,heads,128,32,96,4096,layout};g.head_interleaved=true;
            auto file=std::make_unique<File>();auto * backing=file.get();
            const auto width=2*heads*128;
            solid::FileKvStore store(g,std::move(file),4*width*sizeof(solid::Half));
            const auto token=[&](unsigned p) {std::vector<solid::Half> v(width);
                for(unsigned i=0;i<width;++i)v[i]=static_cast<solid::Half>(p*197+i);return v;};
            for(unsigned p=0;p<35;++p)store.append_interleaved(0,p,token(p));
            solid::KvBlock block;
            auto memory=std::make_shared<std::vector<solid::Half>>(32*width,0x7fff);
            block.bind_shared(memory->data(),memory->size(),memory);
            for(unsigned b=0;b<2;++b) {
                auto reads=store.plan_read(0,0,b,block);
                require(reads.size()==(b?0:layout==solid::KvLayout::interleaved?1:2),"grouped K/V request count");
                for(auto r:reads)backing->read_at(reinterpret_cast<unsigned char *>(block.storage())+r.buffer_offset,r.bytes,r.file_offset);
                for(unsigned t=0;t<block.valid_tokens;++t)for(unsigned h=0;h<heads;++h) {
                    auto v=token(b*32+t);
                    require(std::equal(v.begin()+h*256,v.begin()+h*256+128,block.key(t,h)),"grouped K row mismatch");
                    require(std::equal(v.begin()+h*256+128,v.begin()+(h+1)*256,block.value(t,h)),"grouped V row mismatch");
                }
                for(unsigned t=block.valid_tokens;t<32;++t)for(unsigned h=0;h<heads;++h)
                    require(block.key(t,h)[0]==0 && block.value(t,h)[0]==0,"grouped plane padding");
            }
            store.append_interleaved(0,35,token(35));
            auto reads=store.plan_read(0,0,1,block,3);
            for(auto r:reads)backing->read_at(reinterpret_cast<unsigned char *>(block.storage())+r.buffer_offset,r.bytes,r.file_offset);
            require(block.key(3,heads-1)[0]==token(35)[(heads-1)*256],"grouped read prefix extension");
            std::vector<solid::Half> rows(4*width);
            store.read_head_rows(0,31,4,rows.data());
            for(unsigned t=0;t<4;++t) {const auto expected=token(31+t);
                require(std::equal(expected.begin(),expected.end(),rows.begin()+t*width),"grouped prefill row order");}
            if(layout==solid::KvLayout::interleaved)bytes=g.file_bytes();
            else require(bytes==g.file_bytes(),"grouped layout changed reserved file size");
        }
    }
}
}
int main() {
    try {
        const auto separate = run(solid::KvLayout::separate), interleaved = run(solid::KvLayout::interleaved);
        require(separate.read_requests == 32 && interleaved.read_requests == 16, "committed block request count");
        require(separate.read_bytes == interleaved.read_bytes && interleaved.read_bytes == 20480, "logical payload byte count");
        require(separate.write_requests == 2 * interleaved.write_requests && separate.write_bytes == interleaved.write_bytes, "write request consolidation");
        contiguous_plane_reads();
        shared_packed_reads();
        grouped_layout_pair();
        std::cout << "interleaved payload, aligned offsets, tail and request accounting checks passed\n";
        return 0;
    } catch (const std::exception & error) { std::cerr << error.what() << '\n'; return 1; }
}

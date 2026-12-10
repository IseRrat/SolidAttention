// 实现 FP16 KV 的布局寻址、追加、区间读取和逐层写缓冲；直接读模式通过 O_DIRECT 访问文件。
#include "solid/kv_store.hpp"
#include "solid/trace.hpp"
#include "solid/async_reader.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <climits>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>
#ifdef _WIN32
#include <io.h>
#include <share.h>
#include <sys/stat.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/file.h>
#endif
#endif

namespace solid {
namespace {
constexpr std::uint64_t header_bytes = 4096;
std::uint64_t product(std::uint64_t a, std::uint64_t b) {
    if (a != 0 && b > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) / a) {
        throw std::overflow_error("KV size exceeds signed 64-bit offsets");
    }
    return a * b;
}
std::uint64_t align_up(std::uint64_t value, std::uint64_t alignment) {
    const auto remainder = value % alignment;
    if (remainder == 0) return value;
    if (value > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) - alignment + remainder) {
        throw std::overflow_error("KV alignment overflow");
    }
    return value + alignment - remainder;
}
void put_u64(unsigned char * p, std::uint64_t value) {
    for (int i = 0; i < 8; ++i) p[i] = static_cast<unsigned char>(value >> (8 * i));
}
class NativeFile final : public RandomAccessFile {
public:
    int native_handle() const override { return fd_; }
    NativeFile(std::filesystem::path path, bool remove_on_close, bool reuse) :
        path_(std::move(path)), remove_(remove_on_close), reuse_(reuse) {
        bool existing = false;
#ifdef _WIN32
        auto status = _wsopen_s(&fd_, path_.c_str(), _O_CREAT | _O_EXCL | _O_RDWR | _O_BINARY,
                               _SH_DENYRW, _S_IREAD | _S_IWRITE);
        if (status == EEXIST && reuse_) {
            existing = true;
            status = _wsopen_s(&fd_, path_.c_str(), _O_RDWR | _O_BINARY, _SH_DENYRW, _S_IREAD | _S_IWRITE);
        }
        if (status != 0) throw std::system_error(status, std::generic_category(), "create KV file");
#else
        fd_ = ::open(path_.c_str(), O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, 0600);
        if (fd_ < 0 && errno == EEXIST && reuse_) {
            existing = true;
            fd_ = ::open(path_.c_str(), O_RDWR | O_CLOEXEC);
        }
        if (fd_ < 0) throw std::system_error(errno, std::generic_category(), "create KV file");
#endif
        try {
#ifdef __linux__
            // 固定文件由串行实验复用，持锁到关闭，防止两个任务同时覆盖。
            if (::flock(fd_, LOCK_EX | LOCK_NB) != 0) fail("lock KV session file");
#endif
            if (existing) {
                std::array<char, 8> magic{};
                if (read_at(magic.data(), magic.size(), 0) != magic.size() ||
                    std::memcmp(magic.data(), "SOLIDKV1", magic.size()) != 0) {
                    throw std::runtime_error("reuse_session_file requires an existing SolidAttention KV file");
                }
            }
        } catch (...) {
#ifdef _WIN32
            _close(fd_);
#else
            ::close(fd_);
#endif
            fd_ = -1;
            throw;
        }
    }
    ~NativeFile() override {
#ifdef _WIN32
        if (fd_ >= 0) _close(fd_);
#else
        if (fd_ >= 0) ::close(fd_);
#ifdef __linux__
        if (direct_fd_ >= 0) ::close(direct_fd_);
#endif
#endif
        if (remove_) { std::error_code error; std::filesystem::remove(path_, error); }
    }
    void enable_direct_reads() override {
#ifdef __linux__
        if (direct_fd_>=0) return;
        if (::fdatasync(fd_)!=0) fail("flush KV before enabling direct reads");
        direct_fd_=::open(path_.c_str(),O_RDONLY | O_CLOEXEC | O_DIRECT);
        if (direct_fd_<0) fail("open KV file for direct reads");
#ifdef STATX_DIOALIGN
        struct statx attributes{};
        if (::statx(direct_fd_,"",AT_EMPTY_PATH,STATX_DIOALIGN,&attributes)==0 && (attributes.stx_mask&STATX_DIOALIGN)) {
            if (!attributes.stx_dio_mem_align || !attributes.stx_dio_offset_align) {
                throw std::runtime_error("KV filesystem does not support direct reads");
            }
            address_alignment_=attributes.stx_dio_mem_align;
            offset_alignment_=attributes.stx_dio_offset_align;
        }
#endif
#else
        throw std::runtime_error("direct KV reads require Linux");
#endif
    }
    KvReadRequest prepare_read(void * destination,std::size_t bytes,std::uint64_t offset) const override {
        KvReadRequest result{fd_,destination,bytes,offset,{}};
#ifdef __linux__
        if (direct_fd_>=0) {
            check_offset(offset);
            if (bytes>static_cast<std::uint64_t>(INT64_MAX)-offset) throw std::overflow_error("direct KV read size");
            result.fd=direct_fd_;
            if (offset%offset_alignment_ || bytes%offset_alignment_ ||
                reinterpret_cast<std::uintptr_t>(destination)%address_alignment_) {
                result.skip=offset%offset_alignment_;
                result.offset=offset-result.skip;
                result.bytes=align_up(bytes+result.skip,offset_alignment_);
                if (result.bytes>INT_MAX) throw std::overflow_error("aligned KV read size");
                result.destination=destination;
                result.logical_bytes=bytes;
                std::size_t space=result.bytes+address_alignment_-1;
                result.scratch.reset(new unsigned char[space]);
                result.buffer=result.scratch.get();
                if (!std::align(address_alignment_,result.bytes,result.buffer,space)) throw std::logic_error("KV read alignment");
            }
        }
#endif
        return result;
    }
    std::size_t read_at(void * destination, std::size_t bytes, std::uint64_t offset) override {
        check_offset(offset);
#ifdef _WIN32
        if (_lseeki64(fd_, static_cast<__int64>(offset), SEEK_SET) < 0) fail("seek KV read");
        int n;
        do { n = _read(fd_, destination, static_cast<unsigned int>(std::min<std::size_t>(bytes, INT_MAX))); } while (n < 0 && errno == EINTR);
#else
        auto request=prepare_read(destination,std::min<std::size_t>(bytes,INT_MAX),offset);
        ssize_t n;
        do { n = ::pread(request.fd,request.buffer,request.bytes,static_cast<off_t>(request.offset)); } while (n < 0 && errno == EINTR);
        n=request.finish(n);
#endif
        if (n < 0) fail("read KV file");
        return static_cast<std::size_t>(n);
    }
    std::size_t write_at(const void * source, std::size_t bytes, std::uint64_t offset) override {
        check_offset(offset);
#ifdef _WIN32
        if (_lseeki64(fd_, static_cast<__int64>(offset), SEEK_SET) < 0) fail("seek KV write");
        int n;
        do { n = _write(fd_, source, static_cast<unsigned int>(std::min<std::size_t>(bytes, INT_MAX))); } while (n < 0 && errno == EINTR);
#else
        ssize_t n;
        do { n = ::pwrite(fd_, source, std::min<std::size_t>(bytes, INT_MAX), static_cast<off_t>(offset)); } while (n < 0 && errno == EINTR);
#endif
        if (n < 0) fail("write KV file");
        return static_cast<std::size_t>(n);
    }
    void resize(std::uint64_t bytes) override {
        check_offset(bytes);
        // 只重置逻辑会话：保留大文件的空间，避免缩小后再次分配新区段。
#ifdef _WIN32
        struct _stat64 attributes{};
        if (_fstat64(fd_, &attributes) != 0) fail("stat KV file");
        if (reuse_) bytes = std::max(bytes, static_cast<std::uint64_t>(attributes.st_size));
        const auto status = _chsize_s(fd_, bytes);
        if (status != 0) throw std::system_error(status, std::generic_category(), "resize KV file");
#else
        struct stat attributes{};
        if (::fstat(fd_, &attributes) != 0) fail("stat KV file");
        if (reuse_) bytes = std::max(bytes, static_cast<std::uint64_t>(attributes.st_size));
        if (::ftruncate(fd_, static_cast<off_t>(bytes)) != 0) fail("resize KV file");
#ifdef __linux__
        if (bytes && ::fallocate(fd_, 0, 0, static_cast<off_t>(bytes)) != 0) fail("preallocate KV file");
#endif
#endif
    }
private:
    int fd_ = -1;
#ifdef __linux__
    int direct_fd_ = -1;
    std::size_t address_alignment_ = 4096, offset_alignment_ = 4096;
#endif
    std::filesystem::path path_;
    bool remove_;
    bool reuse_;
    static void check_offset(std::uint64_t value) {
        if (value > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
            throw std::overflow_error("file offset overflow");
        }
    }
    [[noreturn]] static void fail(const char * operation) {
        throw std::system_error(errno, std::generic_category(), operation);
    }
};
} // namespace

std::int64_t KvReadRequest::finish(std::int64_t transferred) const {
    if (!scratch || transferred<0) return transferred;
    const auto read=static_cast<std::uint64_t>(transferred);
    const auto copied=read>skip?std::min<std::uint64_t>(logical_bytes,read-skip):0;
    if (copied) std::memcpy(destination,static_cast<const unsigned char *>(buffer)+skip,copied);
    return static_cast<std::int64_t>(copied);
}

Half to_half(float value) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    const auto sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000);
    const auto exponent = (bits >> 23) & 255;
    const auto fraction = bits & 0x7fffff;
    if (exponent == 255) return static_cast<Half>(sign | 0x7c00 | (fraction ? 0x200 : 0));
    const int e = static_cast<int>(exponent) - 127;
    if (e > 15) return static_cast<Half>(sign | 0x7c00);
    if (e < -25) return sign;
    if (e < -14) {
        const auto mantissa = fraction | 0x800000;
        const int shift = -e - 1;
        auto rounded = mantissa >> shift;
        const auto remainder = mantissa & ((std::uint32_t{1} << shift) - 1);
        const auto midpoint = std::uint32_t{1} << (shift - 1);
        if (remainder > midpoint || (remainder == midpoint && (rounded & 1))) ++rounded;
        return static_cast<Half>(sign | rounded);
    }
    auto rounded = (static_cast<std::uint32_t>(e + 15) << 10) | (fraction >> 13);
    const auto remainder = fraction & 0x1fff;
    if (remainder > 0x1000 || (remainder == 0x1000 && (rounded & 1))) ++rounded;
    return static_cast<Half>(sign | rounded);
}

float from_half(Half value) {
    const std::uint32_t sign = static_cast<std::uint32_t>(value & 0x8000) << 16;
    const auto exponent = (value >> 10) & 31;
    auto fraction = static_cast<std::uint32_t>(value & 1023);
    std::uint32_t bits;
    if (exponent == 0) {
        if (fraction == 0) bits = sign;
        else {
            int e = -14;
            while ((fraction & 0x400) == 0) { fraction <<= 1; --e; }
            bits = sign | (static_cast<std::uint32_t>(e + 127) << 23) | ((fraction & 1023) << 13);
        }
    } else if (exponent == 31) bits = sign | 0x7f800000 | (fraction << 13);
    else bits = sign | (static_cast<std::uint32_t>(exponent + 112) << 23) | (fraction << 13);
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

void KvGeometry::validate() const {
    if (layers == 0 || heads == 0 || dimension == 0 || block_tokens == 0 || capacity_tokens == 0 ||
        alignment == 0 || alignment > header_bytes || (alignment & (alignment - 1)) != 0 ||
        (layout != KvLayout::separate && layout != KvLayout::interleaved) ||
        (contiguous_planes && layout != KvLayout::separate) || file_capacity() < capacity_tokens ||
        (head_interleaved && contiguous_planes)) {
        throw std::invalid_argument("invalid KV geometry");
    }
    (void) file_bytes();
}
std::uint64_t KvGeometry::blocks_per_head() const {
    if (block_tokens == 0) throw std::invalid_argument("block_tokens must be positive");
    return (static_cast<std::uint64_t>(capacity_tokens) + block_tokens - 1) / block_tokens;
}
std::uint64_t KvGeometry::file_blocks_per_head() const {
    if (block_tokens == 0) throw std::invalid_argument("block_tokens must be positive");
    return (static_cast<std::uint64_t>(file_capacity()) + block_tokens - 1) / block_tokens;
}
std::uint64_t KvGeometry::plane_bytes() const {
    return product(product(block_tokens, cache_width()), sizeof(Half));
}
std::uint64_t KvGeometry::slot_bytes() const {
    if (alignment == 0) throw std::invalid_argument("alignment must be positive");
    return layout == KvLayout::separate ? product(2, align_up(plane_bytes(), alignment)) :
        align_up(product(2, plane_bytes()), alignment);
}
std::uint64_t KvGeometry::value_offset() const {
    return align_up(contiguous_planes ? product(product(file_capacity(), token_width()), sizeof(Half)) : plane_bytes(), alignment);
}
std::uint64_t KvGeometry::file_bytes() const {
    const auto layer_bytes = contiguous_planes ? product(2, value_offset()) :
        product(product(cache_heads(), file_blocks_per_head()), slot_bytes());
    const auto data = product(layers, layer_bytes);
    if (data > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) - header_bytes) {
        throw std::overflow_error("KV file size overflow");
    }
    return data + header_bytes;
}
std::uint64_t KvGeometry::block_offset(std::uint32_t layer, std::uint32_t head, std::uint64_t block) const {
    if (layer >= layers || head >= cache_heads() || block >= blocks_per_head()) throw std::out_of_range("KV block identity");
    if (head_interleaved) {
        // token 步长为 2H；H 是全部 KV 头的总宽度。
        return header_bytes + product(static_cast<std::uint64_t>(layer) * file_blocks_per_head() + block, slot_bytes());
    }
    if (contiguous_planes) {
        return header_bytes + product(layer, 2 * value_offset()) +
            product(product(block, block_tokens), token_width() * sizeof(Half)) + product(head, dimension * sizeof(Half));
    }
    const auto index = (static_cast<std::uint64_t>(layer) * heads + head) * file_blocks_per_head() + block;
    return header_bytes + product(index, slot_bytes());
}
std::unique_ptr<RandomAccessFile> create_session_file(const std::filesystem::path & path, bool remove_on_close, bool reuse) {
    return std::make_unique<NativeFile>(path, remove_on_close, reuse);
}
KvStore::KvStore(KvGeometry geometry) : geometry_(geometry) { geometry_.validate(); }
void KvStore::read_rows(std::uint32_t layer, std::uint32_t head, std::uint64_t first, std::uint32_t count,
                        Half * keys, Half * values, std::vector<Half> &) {
    const auto & g = geometry_;
    if (!keys || head >= g.heads || first > length(layer) || count > length(layer) - first) {
        throw std::invalid_argument("KV row range");
    }
    KvBlock block;
    const auto device_head = g.head_interleaved ? 0 : head;
    const auto block_head = g.head_interleaved ? head : 0;
    for (std::uint32_t copied = 0; copied < count;) {
        const auto position = first + copied;
        read(layer, device_head, position / g.block_tokens, block);
        const auto row = position % g.block_tokens;
        if (row >= block.valid_tokens) throw std::logic_error("incomplete KV row range");
        const auto take = std::min<std::uint32_t>(count - copied, block.valid_tokens - row);
        if (!values && g.layout == KvLayout::interleaved && !g.head_interleaved) {
            std::copy_n(block.key(row), static_cast<std::size_t>(take) * 2 * g.dimension,
                        keys + static_cast<std::size_t>(copied) * 2 * g.dimension);
        } else {
            for (std::uint32_t i = 0; i < take; ++i) {
                const auto offset = static_cast<std::size_t>(copied + i) * g.dimension;
                std::copy_n(block.key(row + i, block_head), g.dimension, keys + (values ? offset : 2 * offset));
                std::copy_n(block.value(row + i, block_head), g.dimension, values ? values + offset : keys + 2 * offset + g.dimension);
            }
        }
        copied += take;
    }
}
std::vector<KvReadSegment> KvStore::plan_read(std::uint32_t layer, std::uint32_t head, std::uint64_t block,
                                            KvBlock & destination, std::uint32_t) {
    read(layer, head, block, destination);
    return {};
}
Half * KvBlock::key(std::size_t row, std::uint32_t head) {
    const auto step = layout == KvLayout::interleaved ? 2 : 1;
    return storage() + row * dimension * heads * step + head * step * dimension;
}
void KvBlock::bind_shared(Half * address, std::size_t elements, std::shared_ptr<void> owner) {
    if (!address || !elements || !owner) throw std::invalid_argument("shared KV storage requires an address and owner");
    shared=std::make_shared<SharedStorage>(SharedStorage{address,elements,std::move(owner)});
    std::vector<Half>().swap(data);
}
void KvBlock::clear_storage(std::size_t elements) {
    if (shared) {
        if (elements!=shared->elements) throw std::invalid_argument("shared KV storage shape mismatch");
        std::fill_n(shared->address,elements,Half{0});
    } else data.assign(elements,0);
}
Half * KvBlock::value(std::size_t row, std::uint32_t head) {
    return key(row, head) + (layout == KvLayout::interleaved ? dimension : static_cast<std::size_t>(capacity) * dimension * heads);
}
const Half * KvBlock::key(std::size_t row, std::uint32_t head) const { return const_cast<KvBlock *>(this)->key(row, head); }
const Half * KvBlock::value(std::size_t row, std::uint32_t head) const { return const_cast<KvBlock *>(this)->value(row, head); }
void KvStore::append(std::uint32_t layer, std::uint64_t position,
                     const std::vector<Half> & keys, const std::vector<Half> & values) {
    if (keys.size() != static_cast<std::size_t>(geometry_.heads) * geometry_.dimension || values.size() != keys.size()) {
        throw std::invalid_argument("KV append requires complete heads");
    }
    std::vector<Half> kv(keys.size() * 2);
    for (std::uint32_t head = 0; head < geometry_.heads; ++head) {
        std::copy_n(keys.data() + head * geometry_.dimension, geometry_.dimension, kv.data() + head * 2 * geometry_.dimension);
        std::copy_n(values.data() + head * geometry_.dimension, geometry_.dimension, kv.data() + (head * 2 + 1) * geometry_.dimension);
    }
    append_interleaved(layer, position, kv);
}
void KvStore::validate_append(std::uint32_t layer, std::uint64_t position, std::uint64_t current,
                             const std::vector<Half> & kv) const {
    if (layer >= geometry_.layers || position != current || position >= geometry_.capacity_tokens ||
        kv.size() != static_cast<std::uint64_t>(geometry_.heads) * 2 * geometry_.dimension) {
        throw std::invalid_argument("KV append requires consecutive positions and complete heads");
    }
}
void KvStore::prepare_block(std::uint32_t layer, std::uint32_t head, std::uint64_t block,
                           std::uint64_t current, KvBlock & result) const {
    (void) geometry_.block_offset(layer, head, block);
    const auto first = block * geometry_.block_tokens;
    if (first >= current) throw std::out_of_range("KV block has no valid tokens");
    result.first_position = first;
    result.valid_tokens = static_cast<std::uint32_t>(std::min<std::uint64_t>(geometry_.block_tokens, current - first));
    result.version = result.valid_tokens;
    result.layout = geometry_.layout;
    result.dimension = geometry_.dimension;
    result.capacity = geometry_.block_tokens;
    result.heads = geometry_.head_interleaved ? geometry_.heads : 1;
    const auto elements=static_cast<std::size_t>(geometry_.block_tokens)*2*geometry_.cache_width();
    if (geometry_.head_interleaved && result.shared) {
        if(result.shared->elements!=elements) throw std::invalid_argument("shared KV storage shape mismatch");
        // Solid 的读盘/待写 KV 会覆盖全部有效 token；无需先在 CPU 把这些字节清零。
        // 只清最后一个不完整块的 padding，仍由原完成事件保护读盘和 GPU 消费。
        const auto planes=geometry_.layout==KvLayout::interleaved?1u:2u;
        const auto used=static_cast<std::size_t>(result.valid_tokens)*2*geometry_.cache_width()/planes;
        for (unsigned p=0;p<planes;++p)
            std::fill_n(result.storage()+p*elements/planes+used,elements/planes-used,Half{0});
    } else result.clear_storage(elements);
}
MemoryKvStore::MemoryKvStore(KvGeometry geometry) : KvStore(geometry), data_(geometry.layers), lengths_(geometry.layers, 0) {
    const auto elements = static_cast<std::size_t>(geometry.capacity_tokens) * geometry.heads * 2 * geometry.dimension;
    for (auto & data : data_) data.reserve(elements);
}
void MemoryKvStore::append_interleaved(std::uint32_t layer, std::uint64_t position, const std::vector<Half> & kv) {
    const auto current = length(layer);
    validate_append(layer, position, current, kv);
    auto & data = data_[layer];
    data.insert(data.end(), kv.begin(), kv.end());
    ++lengths_[layer];
}
void MemoryKvStore::read(std::uint32_t layer, std::uint32_t head, std::uint64_t block, KvBlock & result) {
    prepare_block(layer, head, block, length(layer), result);
    if (geometry_.head_interleaved && geometry_.layout==KvLayout::interleaved) {
        const auto width = 2 * geometry_.cache_width();
        std::copy_n(data_[layer].data() + result.first_position * width, result.valid_tokens * width, result.storage());
        return;
    }
    for (std::uint32_t i = 0; i < result.valid_tokens; ++i)
        for (std::uint32_t h=0;h<result.heads;++h) {
            const auto source = ((result.first_position + i) * geometry_.heads + head+h) * 2 * geometry_.dimension;
            std::copy_n(data_[layer].data() + source, geometry_.dimension, result.key(i,h));
            std::copy_n(data_[layer].data() + source + geometry_.dimension, geometry_.dimension, result.value(i,h));
        }
}
std::uint64_t MemoryKvStore::length(std::uint32_t layer) const { return lengths_.at(layer); }
std::uint64_t MemoryKvStore::resident_bytes() const {
    std::uint64_t total = lengths_.capacity() * sizeof(std::uint64_t) + data_.capacity() * sizeof(std::vector<Half>);
    for (const auto & data : data_) total += data.capacity() * sizeof(Half);
    return total;
}
FileKvStore::FileKvStore(KvGeometry geometry, std::unique_ptr<RandomAccessFile> file, std::size_t buffer_bytes) :
    KvStore(geometry), file_(std::move(file)), pending_(geometry.layers), lengths_(geometry.layers, 0),
    committed_(geometry.layers, 0), token_elements_(static_cast<std::size_t>(geometry.heads) * 2 * geometry.dimension),
    pending_tokens_(buffer_bytes / sizeof(Half) / token_elements_) {
    if (!file_ || pending_tokens_ == 0) throw std::invalid_argument("write buffer must fit one token across all KV heads");
    const std::uint16_t endian = 1;
    if (*reinterpret_cast<const unsigned char *>(&endian) != 1) throw std::invalid_argument("KV v1 requires little-endian storage");
    for (auto & pending : pending_) pending.values.reserve(pending_tokens_ * token_elements_);
    if (!geometry_.head_interleaved || geometry_.layout==KvLayout::separate) scratch_.reserve(pending_tokens_ * token_elements_);
    file_->resize(geometry.file_bytes());
    std::array<unsigned char, header_bytes> header{};
    std::memcpy(header.data(), "SOLIDKV1", 8);
    const std::uint64_t fields[] = {1, header_bytes, geometry.layers, geometry.heads, geometry.dimension,
        geometry.block_tokens, geometry.file_capacity(), geometry.alignment, static_cast<std::uint32_t>(geometry.layout),
        sizeof(Half), geometry.contiguous_planes, geometry.head_interleaved, geometry.contiguous_planes};
    for (std::size_t i = 0; i < std::size(fields); ++i) put_u64(header.data() + 8 + i * 8, fields[i]);
    write_exact(header.data(), header.size(), 0);
    stats_ = {};
}
void FileKvStore::check_ready() const { if (failed_) throw std::runtime_error("KV session failed during I/O"); }
void FileKvStore::read_exact(void * destination, std::size_t bytes, std::uint64_t offset) {
    auto * data = static_cast<unsigned char *>(destination);
    std::size_t done = 0;
    try {
        while (done < bytes) {

            const auto n = file_->read_at(data + done, bytes - done, offset + done);

            ++stats_.read_requests;
            if (n == 0 || n > bytes - done) throw std::runtime_error("incomplete KV read at " + std::to_string(offset + done));
            stats_.read_bytes += n;
            done += n;
        }
    } catch (...) { failed_ = true; throw; }
}
void FileKvStore::write_exact(const void * source, std::size_t bytes, std::uint64_t offset) {
    const auto * data = static_cast<const unsigned char *>(source);
    std::size_t done = 0;
    try {
        while (done < bytes) {

            const auto n = file_->write_at(data + done, bytes - done, offset + done);

            ++stats_.write_requests;
            if (n == 0 || n > bytes - done) throw std::runtime_error("incomplete KV write at " + std::to_string(offset + done));
            stats_.write_bytes += n;
            done += n;
        }
    } catch (...) { failed_ = true; throw; }
}
void FileKvStore::append_interleaved(std::uint32_t layer, std::uint64_t position, const std::vector<Half> & kv) {
    check_ready();
    validate_append(layer, position, length(layer), kv);
    if (writing_layer_ == layer) throw std::logic_error("KV append before the layer's write completed");
    auto & pending = pending_.at(layer);
    if (pending.values.size() / token_elements_ == pending_tokens_) flush_layer(layer);
    if (pending.values.empty()) pending.first = position;
    pending.values.insert(pending.values.end(), kv.begin(), kv.end());
    ++lengths_[layer];
}
void FileKvStore::flush_layer(std::uint32_t layer) {
    if (pending_.at(layer).values.empty()) return;
    trace::Scope phase("CPU->SSD Store", layer);
    const auto segments = begin_write(layer);
    try {
        for (const auto & segment : segments) write_exact(segment.source, segment.bytes, segment.file_offset);
    } catch (...) { complete_write(layer, false); throw; }
    complete_write(layer, true);
}
bool FileKvStore::write_buffer_full(std::uint32_t layer) const {
    check_ready();
    return pending_.at(layer).values.size() / token_elements_ == pending_tokens_;
}
std::vector<KvWriteSegment> FileKvStore::begin_write(std::uint32_t layer) {
    check_ready();
    if (writing_layer_) throw std::logic_error("KV write workspace is in use");
    const auto & pending = pending_.at(layer);
    if (pending.values.empty()) throw std::logic_error("cannot start an empty KV write");
    const auto count = pending.values.size() / token_elements_;
    const auto dimension = geometry_.dimension;
    if (!geometry_.head_interleaved || geometry_.layout==KvLayout::separate) scratch_.resize(pending.values.size());
    std::vector<KvWriteSegment> segments;
    auto * packed = scratch_.data();
    if (geometry_.contiguous_planes) {
        const auto width = geometry_.token_width();
        const auto elements = count * width;
        for (std::size_t row = 0; row < count; ++row) {
            for (std::uint32_t head = 0; head < geometry_.heads; ++head) {
                const auto source = row * token_elements_ + head * 2 * dimension;
                const auto target = row * width + head * dimension;
                std::copy_n(pending.values.data() + source, dimension, packed + target);
                std::copy_n(pending.values.data() + source + dimension, dimension, packed + elements + target);
            }
        }
        const auto offset = geometry_.block_offset(layer, 0, pending.first / geometry_.block_tokens) +
            (pending.first % geometry_.block_tokens) * width * sizeof(Half);
        const auto bytes = elements * sizeof(Half);
        segments = {{offset, packed, bytes}, {offset + geometry_.value_offset(), packed + elements, bytes}};
        writing_layer_ = layer;
        return segments;
    }
    for (std::size_t first = 0; first < count;) {
        const auto position = pending.first + first;
        const auto in_block = position % geometry_.block_tokens;
        const auto take = std::min<std::size_t>(count - first, geometry_.block_tokens - in_block);
        if (geometry_.head_interleaved) {
            if (geometry_.layout==KvLayout::separate) {
                const auto width=geometry_.token_width();
                for (std::size_t row=0;row<take;++row) for (std::uint32_t h=0;h<geometry_.heads;++h) {
                    const auto * source=pending.values.data()+(first+row)*token_elements_+h*2*dimension;
                    std::copy_n(source,dimension,packed+row*width+h*dimension);
                    std::copy_n(source+dimension,dimension,packed+take*width+row*width+h*dimension);
                }
                const auto offset=geometry_.block_offset(layer,0,position/geometry_.block_tokens)+in_block*width*sizeof(Half);
                const auto bytes=take*width*sizeof(Half);
                segments.push_back({offset,packed,bytes});
                segments.push_back({offset+geometry_.value_offset(),packed+take*width,bytes});
                packed+=2*take*width;
                first+=take;
                continue;
            }
            // pending 已经是 [token][head][K,V]，直接写回，不做逐头重新拼装。
            segments.push_back({geometry_.block_offset(layer, 0, position / geometry_.block_tokens) +
                in_block * token_elements_ * sizeof(Half), pending.values.data() + first * token_elements_,
                take * token_elements_ * sizeof(Half)});
            first += take;
            continue;
        }
        for (std::uint32_t head = 0; head < geometry_.heads; ++head) {
            const auto offset = geometry_.block_offset(layer, head, position / geometry_.block_tokens);
            if (geometry_.layout == KvLayout::separate) {
                for (std::size_t i = 0; i < take; ++i) {
                    const auto source = (first + i) * token_elements_ + head * 2 * dimension;
                    std::copy_n(pending.values.data() + source, dimension, packed + i * dimension);
                    std::copy_n(pending.values.data() + source + dimension, dimension, packed + (take + i) * dimension);
                }
                const auto bytes = take * dimension * sizeof(Half);
                segments.push_back({offset + in_block * dimension * sizeof(Half), packed, bytes});
                segments.push_back({offset + geometry_.value_offset() + in_block * dimension * sizeof(Half),
                                    packed + take * dimension, bytes});
            } else {
                for (std::size_t i = 0; i < take; ++i) {
                    std::copy_n(pending.values.data() + (first + i) * token_elements_ + head * 2 * dimension,
                                2 * dimension, packed + i * 2 * dimension);
                }
                segments.push_back({offset + in_block * 2 * dimension * sizeof(Half), packed, take * 2 * dimension * sizeof(Half)});
            }
            packed += take * 2 * dimension;
        }
        first += take;
    }
    writing_layer_ = layer;
    return segments;
}
void FileKvStore::complete_write(std::uint32_t layer, bool success) {
    if (writing_layer_ != layer) throw std::logic_error("KV write receipt has a different layer");
    writing_layer_.reset();
    if (!success) { failed_ = true; return; }
    auto & pending = pending_.at(layer);
    committed_[layer] = pending.first + pending.values.size() / token_elements_;
    pending.values.clear();
    pending.first = committed_[layer];
}
void FileKvStore::read(std::uint32_t layer, std::uint32_t head, std::uint64_t block, KvBlock & result) {
    if (geometry_.contiguous_planes) {
        prepare_block(layer, head, block, length(layer), result);
        std::vector<Half> scratch;
        read_rows(layer, head, result.first_position, result.valid_tokens, result.key(0), result.value(0), scratch);
        return;
    }
    const auto segments = plan_read(layer, head, block, result);
    for (const auto & segment : segments) {
        read_exact(reinterpret_cast<unsigned char *>(result.storage()) + segment.buffer_offset, segment.bytes, segment.file_offset);
    }
}
void FileKvStore::read_rows(std::uint32_t layer, std::uint32_t head, std::uint64_t first, std::uint32_t count,
                            Half * keys, Half * values, std::vector<Half> & scratch) {
    const auto & g = geometry_;
    if (g.contiguous_planes) {
        if (!keys || head >= g.heads) throw std::invalid_argument("invalid KV head row destination");
        const auto elements = count * g.token_width();
        if (!elements) return;
        scratch.resize(2 * elements);
        read_separate_rows(layer, {{first, count, scratch.data(), scratch.data() + elements}}, nullptr, 2);
        for (std::size_t row = 0; row < count; ++row) {
            const auto source = row * g.token_width() + head * g.dimension;
            const auto target = row * g.dimension;
            std::copy_n(scratch.data() + source, g.dimension, keys + (values ? target : 2 * target));
            std::copy_n(scratch.data() + elements + source, g.dimension,
                values ? values + target : keys + 2 * target + g.dimension);
        }
        return;
    }
    const bool packed = g.layout == KvLayout::interleaved && !g.head_interleaved && g.slot_bytes() == 2 * g.plane_bytes() && !values;
    if (!packed) {
        KvStore::read_rows(layer, head, first, count, keys, values, scratch);
        return;
    }
    const auto size = length(layer);
    if (!keys || head >= g.heads || first > size || count > size - first) throw std::invalid_argument("KV row range");
    const auto committed = committed_[layer] > first ? std::min<std::uint64_t>(count, committed_[layer] - first) : 0;
    if (committed) {
        const auto offset = g.block_offset(layer, head, first / g.block_tokens) +
            (first % g.block_tokens) * 2 * g.dimension * sizeof(Half);
        read_exact(keys, 2 * committed * g.dimension * sizeof(Half), offset);
    }
    const auto & pending = pending_[layer];
    for (auto i = committed; i < count; ++i) {
        const auto source = (first + i - pending.first) * token_elements_ + head * 2 * g.dimension;
        std::copy_n(pending.values.data() + source, 2 * g.dimension, keys + i * 2 * g.dimension);
    }
}

void FileKvStore::read_head_rows(std::uint32_t layer, std::uint64_t first, std::uint32_t count, Half * destination) {
    const auto & g=geometry_;
    const auto size=length(layer);
    if (!g.head_interleaved || !destination || first>size || count>size-first)
        throw std::invalid_argument("grouped KV row range");
    if (g.layout==KvLayout::separate) {
        KvBlock block;
        for (std::uint32_t done=0;done<count;) {
            const auto p=first+done;
            read(layer,0,p/g.block_tokens,block);
            const auto take=std::min<std::uint32_t>(count-done,block.valid_tokens-p%g.block_tokens);
            for (std::uint32_t i=0;i<take;++i) for (std::uint32_t h=0;h<g.heads;++h) {
                auto * target=destination+(done+i)*token_elements_+h*2*g.dimension;
                std::copy_n(block.key(p%g.block_tokens+i,h),g.dimension,target);
                std::copy_n(block.value(p%g.block_tokens+i,h),g.dimension,target+g.dimension);
            }
            done+=take;
        }
        return;
    }
    const auto committed=committed_[layer]>first?std::min<std::uint64_t>(count, committed_[layer]-first):0;
    for (std::size_t done=0; done<committed;) {
        const auto position=first+done;
        const auto take=g.slot_bytes()==2*g.cache_width()*g.block_tokens*sizeof(Half) ? committed-done :
            std::min<std::uint64_t>(committed-done,g.block_tokens-position%g.block_tokens);
        read_exact(destination+done*token_elements_,take*token_elements_*sizeof(Half),
            g.block_offset(layer,0,position/g.block_tokens)+(position%g.block_tokens)*token_elements_*sizeof(Half));
        done+=take;
    }
    if (count>committed) {
        const auto & pending=pending_[layer];
        std::copy_n(pending.values.data()+(first+committed-pending.first)*token_elements_,
            (count-committed)*token_elements_,destination+committed*token_elements_);
    }
}
void FileKvStore::read_separate_rows(std::uint32_t layer, const std::vector<KvRowRange> & ranges, AsyncReader * reader,
                                     std::size_t depth) {
    if (ranges.empty()) return;
    const auto & g = geometry_;
    const auto size = length(layer);
    if (!g.contiguous_planes || !depth) throw std::invalid_argument("invalid separate KV read batch");
    const bool asynchronous = reader && native_handle() >= 0;
    const auto committed = committed_[layer];
    const auto width = g.token_width();

    std::vector<KvReadRequest> requests;
    if (asynchronous) requests.reserve(depth);
    const auto finish_batch = [&] {
        if (requests.empty()) return;
        for (std::size_t i = 0; i < requests.size(); ++i) {
            const auto & read = requests[i];
            if (!reader->submit(i + 1, read.fd, read.buffer, read.bytes, read.offset)) throw std::runtime_error("KV read queue capacity");
        }
        reader->flush();
        for (std::size_t i = 0; i < requests.size(); ++i) {
            ReadCompletion receipt{};
            if (!reader->poll(receipt, true) || !receipt.id || receipt.id > requests.size()) throw std::runtime_error("missing KV read completion");
            const auto & read = requests[receipt.id - 1];
            const auto bytes = read.scratch ? read.logical_bytes : read.bytes;
            if (read.finish(receipt.result) != static_cast<std::int64_t>(bytes)) throw std::runtime_error("incomplete KV read");
            ++stats_.read_requests;
            stats_.read_bytes += bytes;
        }
        reader->acknowledge_notifications();
        requests.clear();
    };
    try {
        const auto read = [&](Half * destination, std::size_t bytes, std::uint64_t offset) {
            if (asynchronous) {
                requests.push_back(prepare_read(destination, bytes, offset));
                if (requests.size() == depth) finish_batch();
            } else read_exact(destination, bytes, offset);
        };
        for (const auto & range : ranges) {
            const auto [first, count, keys, values] = range;
            if (!keys || !values || first > size || count > size - first) throw std::invalid_argument("invalid KV row range");
            const auto disk = committed > first ? std::min<std::uint64_t>(count, committed - first) : 0;
            if (disk) {
                const auto offset = g.block_offset(layer, 0, first / g.block_tokens) +
                    (first % g.block_tokens) * width * sizeof(Half);
                const auto bytes = disk * width * sizeof(Half);
                read(keys, bytes, offset);
                read(values, bytes, offset + g.value_offset());
            }
            const auto & pending = pending_[layer];
            for (auto i = disk; i < count; ++i) {
                const auto source = (first + i - pending.first) * token_elements_;
                if (source + token_elements_ > pending.values.size()) throw std::logic_error("KV dirty range mismatch");
                for (std::uint32_t head = 0; head < g.heads; ++head) {
                    const auto column = head * g.dimension;
                    std::copy_n(pending.values.data() + source + 2 * column, g.dimension, keys + i * width + column);
                    std::copy_n(pending.values.data() + source + 2 * column + g.dimension, g.dimension, values + i * width + column);
                }
            }
        }
        finish_batch();

    } catch (...) {
        failed_ = true;
        // Keep the aligned buffers alive until the original read completions retire.
        if (asynchronous) try { reader->drain(); } catch (...) { std::terminate(); }
        throw;
    }

}
std::vector<KvReadSegment> FileKvStore::plan_read(std::uint32_t layer, std::uint32_t head, std::uint64_t block,
                                                KvBlock & result, std::uint32_t prefix) {
    check_ready();
    if (geometry_.contiguous_planes) throw std::logic_error("token-major K/V planes use row-range reads");
    if (prefix == 0) prepare_block(layer, head, block, length(layer), result);
    else {
        const auto first = block * geometry_.block_tokens;
        (void) geometry_.block_offset(layer, head, block);
        if (result.first_position != first || result.dimension != geometry_.dimension || result.layout != geometry_.layout ||
            result.capacity != geometry_.block_tokens || result.storage_size() != static_cast<std::size_t>(geometry_.block_tokens) * 2 * geometry_.cache_width() ||
            prefix > result.valid_tokens || first >= length(layer)) {
            throw std::invalid_argument("invalid KV read prefix");
        }
        result.valid_tokens = static_cast<std::uint32_t>(std::min<std::uint64_t>(geometry_.block_tokens, length(layer) - first));
        result.version = result.valid_tokens;
    }
    std::vector<KvReadSegment> segments;
    const auto dimension = geometry_.cache_width();
    const auto offset = geometry_.block_offset(layer, head, block);
    const auto committed = committed_[layer] <= result.first_position ? 0 :
        std::min<std::uint64_t>(result.valid_tokens, committed_[layer] - result.first_position);
    if (committed > prefix) {
        const auto bytes = (committed - prefix) * dimension * sizeof(Half);
        if (geometry_.head_interleaved && geometry_.layout==KvLayout::interleaved) {
            segments.push_back({offset + prefix * token_elements_ * sizeof(Half), prefix * token_elements_ * sizeof(Half),
                static_cast<std::size_t>((committed-prefix)*token_elements_*sizeof(Half))});
        } else if (geometry_.layout == KvLayout::separate) {
            segments.push_back({offset + prefix * dimension * sizeof(Half), prefix * dimension * sizeof(Half), static_cast<std::size_t>(bytes)});
            segments.push_back({offset + geometry_.value_offset() + prefix * dimension * sizeof(Half),
                                (static_cast<std::size_t>(geometry_.block_tokens) + prefix) * dimension * sizeof(Half), static_cast<std::size_t>(bytes)});
        } else {
            segments.push_back({offset + prefix * 2 * dimension * sizeof(Half), prefix * 2 * dimension * sizeof(Half), static_cast<std::size_t>(bytes * 2)});
        }
    }
    const auto & pending = pending_[layer];
    for (auto i = static_cast<std::uint32_t>(std::max<std::uint64_t>(committed, prefix)); i < result.valid_tokens; ++i) {
        const auto source = (result.first_position + i - pending.first) * token_elements_ + head * 2 * geometry_.dimension;
        if (source + 2 * dimension > pending.values.size()) throw std::logic_error("KV dirty range mismatch");
        if (geometry_.head_interleaved && geometry_.layout==KvLayout::interleaved) std::copy_n(pending.values.data()+source, token_elements_, result.key(i));
        else for (std::uint32_t h=0;h<result.heads;++h) {
            const auto * row=pending.values.data()+source+h*2*geometry_.dimension;
            std::copy_n(row, geometry_.dimension, result.key(i,h));
            std::copy_n(row+geometry_.dimension, geometry_.dimension, result.value(i,h));
        }
    }
    return segments;
}
void FileKvStore::flush() {
    check_ready();
    for (std::uint32_t layer = 0; layer < geometry_.layers; ++layer) flush_layer(layer);
}
void FileKvStore::flush_full_layer(std::uint32_t layer) {
    check_ready();
    if (pending_.at(layer).values.size() / token_elements_ == pending_tokens_) flush_layer(layer);
}
std::uint64_t FileKvStore::length(std::uint32_t layer) const { check_ready(); return lengths_.at(layer); }
std::uint64_t FileKvStore::resident_bytes() const {
    return (lengths_.capacity() + committed_.capacity()) * sizeof(std::uint64_t) +
        pending_.capacity() * sizeof(Pending) + scratch_.capacity() * sizeof(Half) + write_buffer_bytes();
}
std::uint64_t FileKvStore::write_buffer_bytes() const {
    std::uint64_t total = 0;
    for (const auto & pending : pending_) total += pending.values.capacity() * sizeof(Half);
    return total;
}
} // namespace solid

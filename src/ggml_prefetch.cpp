// SolidAttention 的图执行接入口：协调评分、SSD→CPU→GPU、当前 KV 归档和下一层预取。
#include "solid/ggml_prefetch.hpp"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#ifdef SOLID_HAVE_CUDA_SELECTION
#include "ggml-cuda.h"
#include <cuda_runtime_api.h>
#endif
#ifdef SOLID_HAVE_SYCL
#include "ggml-sycl.h"
#include "solid/sycl_backend.hpp"
#endif
#include <limits>
#include <chrono>
#include <map>
#include <array>
#include <cstring>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <thread>
#ifdef __linux__
#include <poll.h>
#include <cerrno>
#include <system_error>
#endif

namespace solid {
namespace {
std::unique_ptr<AttentionEvents> attention_events(AttentionSession & session,ggml_backend_t backend,ScheduleMode mode,
                                                  std::unique_ptr<AttentionEvents> supplied) {
    if (supplied) {
        if (mode!=ScheduleMode::sync_reuse) throw std::invalid_argument("device completion requires sync_reuse scheduling");
        return supplied;
    }
#ifdef SOLID_HAVE_CUDA_SELECTION
    // Both CUDA overlap modes need a completion wakeup to keep the existing
    // coordinator progressing while attention runs. Archive/upload fence
    // reuse is still selected separately by ScheduleMode::sync_reuse.
    if (mode!=ScheduleMode::naive && ggml_backend_is_cuda(backend)) {
        auto * registry=ggml_backend_cuda_reg();
        for (std::size_t ordinal=0;ordinal<ggml_backend_reg_dev_count(registry);++ordinal)
            if (ggml_backend_reg_dev_get(registry,ordinal)==ggml_backend_get_device(backend))
                return make_cuda_attention_events(session.geometry().layers,static_cast<int>(ordinal));
        throw std::runtime_error("CUDA attention completion device identity mismatch");
    }
#endif
#ifdef SOLID_HAVE_SYCL
    if (mode==ScheduleMode::sync_reuse && ggml_backend_is_sycl(backend)) {
        return make_sycl_attention_events(session.geometry().layers,solid_sycl_queue(backend));
    }
#endif
    (void) session; (void) backend;
    return {};
}
class GgmlTransport final : public DeviceTransport {
    struct RowCopy { ggml_tensor source{},target{}; };
    struct CopyRecord {
        ggml_backend_event_t event=nullptr;
        std::unique_ptr<std::array<RowCopy,2>> row;
#ifdef SOLID_HAVE_SYCL
        std::unique_ptr<SyclCopyEvent> sycl;
#endif
    };
public:
    GgmlTransport(ggml_backend_t backend, KvGeometry geometry, std::uint32_t per_head, ScheduleMode mode,AttentionEvents * native,bool share_host_cache,bool coalesce_uploads) :
        backend_(backend), geometry_(geometry), per_head_(per_head),native_(native),fixed_groups_(mode!=ScheduleMode::naive) {
        if (!backend) throw std::invalid_argument("invalid GGML prefetch transport");
        stats_.coalesce_uploads=coalesce_uploads;
        if (share_host_cache) {
            if (!ggml_backend_buft_is_host(ggml_backend_get_default_buffer_type(backend))) throw std::invalid_argument("explicit shared cache requires a host-addressable backend");
            shared_=true;
        }
#ifdef SOLID_HAVE_SYCL
        if (ggml_backend_is_sycl(backend) && solid_sycl_shared_kv_supported(backend)) shared_=true;
#endif
        if (shared_ && geometry.layout != KvLayout::interleaved) throw std::invalid_argument("shared KV slots require interleaved storage");
        if (shared_) {
            if (per_head_==UINT32_MAX) throw std::overflow_error("shared cache slot count");
            ++per_head_; // One private current-token block per head.
        }
        const auto tokens = (static_cast<std::uint64_t>(per_head_) * geometry.block_tokens + 31) / 32 * 32;
        if (tokens > INT32_MAX || tokens * geometry.heads > static_cast<std::uint64_t>(INT64_MAX) / (2ull * geometry.dimension * sizeof(Half))) {
            throw std::overflow_error("GGML prefetch transport allocation overflow");
        }
        context_.reset(ggml_init({ggml_tensor_overhead() + 1024, nullptr, true}));
        if (!context_) throw std::runtime_error("device cache metadata allocation");
        tensor_ = geometry.layout == KvLayout::interleaved ?
            ggml_new_tensor_3d(context_.get(), GGML_TYPE_F16, 2 * geometry.cache_width(), tokens, geometry.cache_heads()) :
            ggml_new_tensor_4d(context_.get(), GGML_TYPE_F16, geometry.cache_width(), tokens, geometry.cache_heads(), 2);
        ggml_set_name(tensor_, "solid_prefetch_device_slots");
#ifdef SOLID_HAVE_SYCL
        if (ggml_backend_is_sycl(backend)) {
            sycl_copy_=make_sycl_copy_queue(backend);
            const auto bytes=ggml_backend_buft_get_alloc_size(ggml_backend_get_default_buffer_type(backend), tensor_);
            if (shared_) buffer_.reset(solid_sycl_alloc_shared_kv(backend, bytes),ggml_backend_buffer_free);
            if (shared_ && !buffer_) throw std::runtime_error("shared KV allocation failed");
            if (buffer_) {
                auto * memory=ggml_backend_buffer_get_base(buffer_.get());
                ggml_backend_buffer_set_usage(buffer_.get(), GGML_BACKEND_BUFFER_USAGE_COMPUTE);
                if (ggml_backend_tensor_alloc(buffer_.get(),tensor_,memory)!=GGML_STATUS_SUCCESS) {
                    throw std::runtime_error("SYCL shared KV tensor initialization failed");
                }
                std::memset(memory,0,bytes);
                shared_=true;
                copy_backend_=backend_;
                return;
            }
        }
#endif
        buffer_.reset(ggml_backend_alloc_ctx_tensors(context_.get(), backend),ggml_backend_buffer_free);
        if (!buffer_) throw std::runtime_error("device cache allocation");
        ggml_backend_buffer_set_usage(buffer_.get(), GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        ggml_backend_buffer_clear(buffer_.get(), 0);
        copy_backend_ = backend_;
        if (shared_) return;
        bool pinned_staging=mode != ScheduleMode::naive;
#ifdef SOLID_HAVE_CUDA_SELECTION
        pinned_staging=pinned_staging || ggml_backend_is_cuda(backend_);
#endif
        if (pinned_staging) {
            auto * device = ggml_backend_get_device(backend_);
            if (!device) throw std::runtime_error("copy backend requires a registered device");
#ifdef SOLID_HAVE_SYCL
            if (!sycl_copy_)
#endif
            {
                copy_owner_.reset(ggml_backend_dev_init(device, nullptr));
                if (!copy_owner_) throw std::runtime_error("independent copy backend initialization failed");
                copy_backend_ = copy_owner_.get();
            }
            auto * host_type = ggml_backend_dev_host_buffer_type(device);
            if (!host_type) host_type = ggml_backend_get_default_buffer_type(copy_backend_);
            if (!ggml_backend_buft_is_host(host_type)) throw std::runtime_error("copy staging requires host memory");
            const auto bytes = static_cast<std::size_t>(geometry.heads) * per_head * geometry.block_tokens * 2 * geometry.dimension * sizeof(Half);
            staging_.reset(ggml_backend_buft_alloc_buffer(host_type, bytes),ggml_backend_buffer_free);
            if (!staging_) throw std::runtime_error("pinned copy staging allocation failed");
            stats_.staging_bytes = ggml_backend_buffer_get_size(staging_.get());
        }
#ifdef SOLID_HAVE_CUDA_SELECTION
        if (ggml_backend_is_cuda(backend_)) {
            auto * registry=ggml_backend_cuda_reg();
            for (std::size_t ordinal=0;ordinal<ggml_backend_reg_dev_count(registry);++ordinal) {
                if (ggml_backend_reg_dev_get(registry,ordinal)!=ggml_backend_get_device(backend_)) continue;
                cuda_device_=static_cast<int>(ordinal);
                solid::trace::name_cuda_stream(solid_cuda_queue(backend_), "model.compute");
                if (copy_backend_ != backend_) solid::trace::name_cuda_stream(solid_cuda_queue(copy_backend_), "kv.H2D");
                break;
            }
        }
#endif
        // The inference thread may enqueue the current-row download while
        // the coordinator owns historical uploads. Allocate its private
        // host buffer before either thread starts using the transport.
        if (can_archive_on_attention_stream()) allocate_archive_buffer();
    }
    ~GgmlTransport() override {
        if (!events_.empty() || archive_pending_) {
            try {
                if (archive_on_compute_) synchronize_compute();
                drain();
            } catch (...) { std::terminate(); }
            for (const auto & event : events_) if (event.second.event) ggml_backend_event_free(event.second.event);
            clear_archive();
        }
    }
    std::uint64_t upload(std::uint32_t slot, const KvBlock & block) override {
        if (slot >= geometry_.cache_heads() * static_cast<std::uint64_t>(per_head_) || block.layout != geometry_.layout ||
            block.dimension != geometry_.dimension || block.capacity != geometry_.block_tokens ||
            block.storage_size() != static_cast<std::size_t>(geometry_.block_tokens) * 2 * geometry_.cache_width()) {
            throw std::invalid_argument("device upload shape");
        }
        if (next_ == std::numeric_limits<std::uint64_t>::max()) throw std::overflow_error("copy ticket exhausted");
        const auto id = next_++;
        const auto bytes = block.storage_size() * sizeof(Half);
        if (shared_) {
            if (block.storage()!=shared_slot(slot)) throw std::logic_error("shared upload changed the physical slot");
            events_.emplace(id, CopyRecord{});
            return id;
        }
#ifdef SOLID_HAVE_SYCL
        if (sycl_copy_) {
            auto & record=events_.try_emplace(id).first->second;
            try {
                const auto * source=stage_host(slot,0,block.storage(),bytes);
                for (std::size_t plane=0;plane<planes();++plane)
                    sycl_copy_->copy(static_cast<unsigned char *>(tensor_->data)+slot_offset(slot,plane),
                        static_cast<const unsigned char *>(source)+plane*bytes/planes(),bytes/planes());
                record.sycl=sycl_copy_->fence();
            } catch (...) {
                try { drain(); } catch (...) {}
                events_.erase(id);
                throw;
            }
            return id;
        }
#endif
        auto * device = ggml_backend_get_device(copy_backend_);
        auto * event = device ? ggml_backend_event_new(device) : nullptr;
        try {
            auto & record=events_.try_emplace(id).first->second;
            record.event=event;
            const auto * source=stage_host(slot,0,block.storage(),bytes);
            for (std::size_t plane=0;plane<planes();++plane)
                ggml_backend_tensor_set_async(copy_backend_, tensor_, static_cast<const unsigned char *>(source)+plane*bytes/planes(),
                    slot_offset(slot,plane), bytes/planes());

            if (event) ggml_backend_event_record(event, copy_backend_);
            else ggml_backend_synchronize(copy_backend_);
        } catch (...) {
            ggml_backend_synchronize(copy_backend_);
            events_.erase(id);
            if (event) ggml_backend_event_free(event);
            throw;
        }
        return id;
    }
    bool batches_uploads() const override {
#ifdef SOLID_HAVE_CUDA_SELECTION
        return cuda_device_>=0 && staging_ && !shared_;
#else
        return false;
#endif
    }
    bool coalesces_uploads() const override { return stats_.coalesce_uploads; }
    bool fixed_upload_groups() const override { return fixed_groups_; }
    // 按目标位置整理本批已就绪块；源地址和目标地址都连续时合并 H2D。
    std::uint64_t upload_batch(const std::vector<DeviceUpload> & blocks) override {
        if (!batches_uploads() || blocks.empty()) throw std::logic_error("invalid CUDA KV upload batch");
        if (next_==UINT64_MAX) throw std::overflow_error("copy ticket exhausted");
        struct Range { std::size_t offset; std::uintptr_t source; std::size_t bytes; };
        const auto bytes=static_cast<std::size_t>(geometry_.block_tokens)*2*geometry_.cache_width()*sizeof(Half);
        std::vector<Range> ranges;
        ranges.reserve(blocks.size()*planes());
        for (const auto & copy : blocks) {
            const auto & block=*copy.block;
            if (copy.slot>=static_cast<std::uint64_t>(geometry_.cache_heads())*per_head_ || block.layout!=geometry_.layout ||
                block.dimension!=geometry_.dimension || block.capacity!=geometry_.block_tokens ||
                block.storage_size()!=bytes/sizeof(Half)) throw std::invalid_argument("batched device upload shape");
            const auto * source=stage_host(copy.slot,0,block.storage(),bytes);
            for (std::size_t plane=0;plane<planes();++plane)
                ranges.push_back({slot_offset(copy.slot,plane),reinterpret_cast<std::uintptr_t>(source)+plane*bytes/planes(),bytes/planes()});
        }
        std::sort(ranges.begin(),ranges.end(),[](const Range & a,const Range & b) { return a.offset<b.offset; });
        const auto id=next_++;
        auto & record=events_.try_emplace(id).first->second;
        std::uint64_t submitted=0;
        try {
            auto * device=ggml_backend_get_device(copy_backend_);
            record.event=ggml_backend_event_new(device);
            if (!record.event) throw std::runtime_error("CUDA KV batch completion event allocation failed");
            for (std::size_t i=0;i<ranges.size();) {
                auto range=ranges[i++];
                while (stats_.coalesce_uploads && i<ranges.size() && range.offset+range.bytes==ranges[i].offset &&
                       range.source+range.bytes==ranges[i].source) {
                    range.bytes+=ranges[i++].bytes;
                }
                ggml_backend_tensor_set_async(copy_backend_,tensor_,reinterpret_cast<const void *>(range.source),range.offset,range.bytes);
                ++submitted;
            }

            ggml_backend_event_record(record.event,copy_backend_);
        } catch (...) {
            ggml_backend_synchronize(copy_backend_);
            if (record.event) ggml_backend_event_free(record.event);
            events_.erase(id);
            throw;
        }
        ++stats_.historical_upload_batches;
        stats_.historical_upload_blocks+=blocks.size();
        stats_.historical_upload_ranges+=submitted;
        return id;
    }
    std::optional<DeviceMemory> current_memory() const override {
#ifdef SOLID_HAVE_CUDA_SELECTION
        if (ggml_backend_is_cuda(backend_)) return DeviceMemory::cuda;
#endif
#ifdef SOLID_HAVE_SYCL
        if (sycl_copy_) return DeviceMemory::sycl;
#endif
        auto * device=ggml_backend_get_device(backend_);
        if (device && ggml_backend_dev_type(device)==GGML_BACKEND_DEVICE_TYPE_CPU) return DeviceMemory::host_emulator;
        return {};
    }
    void bind_current(ggml_tensor * source,const CurrentDeviceKv & current) {
        const auto memory=current_memory();
        if (!memory) throw std::invalid_argument("current device transfer backend");
        validate_device_kv(current.kv,*memory,geometry_.heads,geometry_.dimension,1);
        if (!source || source->type!=GGML_TYPE_F16 || !ggml_is_contiguous(source) || source->ne[0]!=2ll*geometry_.dimension ||
            source->ne[1]!=geometry_.heads || source->ne[2]!=1 || source->ne[3]!=1 || source->data!=current.kv.data) {
            throw std::invalid_argument("current device tensor shape or source identity");
        }
        auto * buffer=source->view_src?source->view_src->buffer:source->buffer;
        if (!buffer || (*memory==DeviceMemory::host_emulator)!=ggml_backend_buffer_is_host(buffer) ||
            device_ranges_overlap(source->data,current.kv.elements,sizeof(Half),tensor_->data,
                static_cast<std::size_t>(ggml_nelements(tensor_)),sizeof(Half))) throw std::invalid_argument("current device source buffer or alias");
        if (*memory!=DeviceMemory::host_emulator && ggml_backend_buffer_get_type(buffer)!=ggml_backend_buffer_get_type(tensor_->buffer)) {
            throw std::invalid_argument("current KV and bank use different device buffer types");
        }
        current_source_=source;
    }
    void clear_current() noexcept { current_source_=nullptr; }
    std::uint64_t upload_current(std::uint32_t slot,const KvBlock * block,const CurrentDeviceKv & current,std::uint32_t prefix) override {
        const auto row=static_cast<std::uint32_t>(current.position%geometry_.block_tokens);
        const auto packed_row_bytes=static_cast<std::size_t>(2*geometry_.cache_width())*sizeof(Half);
        const auto row_bytes=packed_row_bytes/planes();
        const auto version=row+(current.unarchived?0:1);
        if (!current_source_ || current_source_->data!=current.kv.data || slot>=static_cast<std::uint64_t>(geometry_.cache_heads())*per_head_ || prefix>row ||
            (version!=0 && !block) || (block && (block->layout!=geometry_.layout || block->dimension!=geometry_.dimension ||
            block->capacity!=geometry_.block_tokens || block->storage_size()!=static_cast<std::size_t>(geometry_.block_tokens)*2*geometry_.cache_width() ||
            block->valid_tokens!=version || block->version!=version || block->first_position!=current.position-row))) {
            throw std::invalid_argument("current device transfer snapshot");
        }
        if (next_==UINT64_MAX) throw std::overflow_error("copy ticket exhausted");
        const auto id=next_++;
        const auto head=slot/per_head_;
        const auto prefix_offset=static_cast<std::size_t>(prefix)*row_bytes;
        const auto prefix_bytes=static_cast<std::size_t>(row-prefix)*row_bytes;
        const auto plane_bytes=static_cast<std::size_t>(geometry_.block_tokens)*row_bytes;
        const auto * current_row=static_cast<const unsigned char *>(current_source_->data)+head*packed_row_bytes;
        const auto prefix_source = [&](std::size_t plane) -> const void * {
            if (!prefix_bytes) return nullptr;
            const auto source_offset=plane*plane_bytes+prefix_offset;
            return stage_host(slot,source_offset,reinterpret_cast<const unsigned char *>(block->storage())+source_offset,prefix_bytes);
        };
#ifdef SOLID_HAVE_SYCL
        if (sycl_copy_) {
            auto & record=events_.try_emplace(id).first->second;
            try {
                for (std::size_t plane=0;plane<planes();++plane) {
                    auto * target=static_cast<unsigned char *>(tensor_->data)+slot_offset(slot,plane);
                    if (prefix_bytes) sycl_copy_->copy(target+prefix_offset,prefix_source(plane),prefix_bytes);
                    sycl_copy_->copy(target+row*row_bytes,current_row+plane*row_bytes,row_bytes);
                }
                record.sycl=sycl_copy_->fence();
            } catch (...) {
                try { drain(); } catch (...) {}
                events_.erase(id);
                throw;
            }
            return id;
        }
#endif
        auto * device=ggml_backend_get_device(copy_backend_);
        auto * event=device?ggml_backend_event_new(device):nullptr;
        try {
            const bool grouped_planes=geometry_.head_interleaved && planes()==2;
            auto rows=grouped_planes?nullptr:std::make_unique<std::array<RowCopy,2>>();
            for (std::size_t plane=0;rows && plane<planes();++plane) {
                (*rows)[plane].source=row_tensor(*current_source_,const_cast<unsigned char *>(current_row)+plane*row_bytes);
                (*rows)[plane].target=row_tensor(*tensor_,static_cast<unsigned char *>(tensor_->data)+slot_offset(slot,plane)+row*row_bytes);
            }
            auto & record=events_.try_emplace(id).first->second;
            record.event=event;
            record.row=std::move(rows);
            for (std::size_t plane=0;plane<planes();++plane) {
                if (prefix_bytes)
                    ggml_backend_tensor_set_async(copy_backend_,tensor_,prefix_source(plane),slot_offset(slot,plane)+prefix_offset,prefix_bytes);
                // Separate K/V use two views covered by the same completion.
                if (grouped_planes) {
                    auto * target=static_cast<unsigned char *>(tensor_->data)+slot_offset(slot,plane)+row*row_bytes;
                    const auto width=geometry_.dimension*sizeof(Half);
                    const auto * source=current_row+plane*width;
#ifdef SOLID_HAVE_CUDA_SELECTION
                    if (cuda_device_>=0) {
                        auto status=cudaSetDevice(cuda_device_);
                        if (status==cudaSuccess) status=cudaMemcpy2DAsync(target,width,source,2*width,width,geometry_.heads,
                            cudaMemcpyDeviceToDevice,static_cast<cudaStream_t>(solid_cuda_queue(copy_backend_)));
                        if (status!=cudaSuccess) throw std::runtime_error(std::string("copy grouped current KV plane: ")+cudaGetErrorString(status));
                    } else
#endif
                    if (current_memory()==DeviceMemory::host_emulator) {
                        for (std::uint32_t h=0;h<geometry_.heads;++h)
                            std::memcpy(target+h*width,source+h*2*width,width);
                    } else throw std::runtime_error("grouped separate current KV requires CUDA or host memory");
                } else ggml_backend_tensor_copy_async(copy_backend_,copy_backend_,&(*record.row)[plane].source,&(*record.row)[plane].target);
            }

            if (event) ggml_backend_event_record(event,copy_backend_);
            else ggml_backend_synchronize(copy_backend_);
        } catch (...) {
            ggml_backend_synchronize(copy_backend_);
            events_.erase(id); if (event) ggml_backend_event_free(event);
            throw;
        }
        return id;
    }
    bool complete(std::uint64_t ticket, bool wait) override {
        const auto found = events_.find(ticket);
        if (found == events_.end()) throw std::logic_error("unknown upload ticket");
#ifdef SOLID_HAVE_SYCL
        if (found->second.sycl && ticket>completed_through_) {
            if (!wait) {
                ++stats_.copy_event_queries;
                if (!found->second.sycl->ready()) return false;
            }
            found->second.sycl->wait();
            completed_through_=ticket;
            stats_.event_waits+=wait;
        }
#endif
        if (found->second.event && ticket > completed_through_ && !wait) {
            if (!native_) return false;
            // Every CUDA upload is recorded on the same ordered copy stream.
            // Query its frontier once: if the newest event is pending, every
            // older ticket is pending too; if it is ready, all are complete.
            const auto latest=events_.rbegin();
            if (latest->second.event) {
                ++stats_.copy_event_queries;
                if (!native_->copy_ready(latest->second.event)) return false;
            }
            completed_through_=latest->first;
        }
        if (found->second.event) {
            if (ticket > completed_through_) {
                ggml_backend_event_synchronize(found->second.event);
                completed_through_=ticket;
                ++stats_.event_waits;
            }
        }
        if (found->second.event) ggml_backend_event_free(found->second.event);
        events_.erase(found);
        return true;
    }
    void drain() override {
#ifdef SOLID_HAVE_SYCL
        if (sycl_copy_) sycl_copy_->drain();
        else
#endif
            ggml_backend_synchronize(copy_backend_);
        ++stats_.backend_drains;
        completed_through_=next_-1;
    }
    void wait_batch() override {
        if (events_.empty()) return;
        ++stats_.batch_groups; stats_.events_coalesced += events_.size();
        const auto latest = events_.rbegin();
        if (latest->first > completed_through_) {
#ifdef SOLID_HAVE_SYCL
            if (sycl_copy_) {
                for (auto i=events_.rbegin(); i!=events_.rend() && i->first>completed_through_; ++i) {
                    if (!i->second.sycl) continue;
                    i->second.sycl->wait();
                    ++stats_.batch_waits;
                    break;
                }
            } else
#endif
            if (latest->second.event) { ggml_backend_event_synchronize(latest->second.event); ++stats_.batch_waits; }
        }
        completed_through_ = next_ - 1;
    }
    // 在模型计算队列建立对已提交 KV 上传的依赖。
    void wait_on_compute() {
#ifdef SOLID_HAVE_SYCL
        if (sycl_copy_) {
            for (auto i=events_.rbegin(); i!=events_.rend(); ++i) {
                if (!i->second.sycl) continue;
                i->second.sycl->wait_on_compute();
                ++stats_.stream_waits;
                break;
            }
            return;
        }
#endif
        if (!events_.empty() && events_.rbegin()->second.event) {
            const auto & last=*events_.rbegin();
            ggml_backend_event_wait(backend_,last.second.event);
            compute_dependency_ticket_=last.first;
            ++stats_.stream_waits;
        }
    }
    void acknowledge_compute_dependency() {
        completed_through_=std::max(completed_through_,compute_dependency_ticket_);
        compute_dependency_ticket_=0;
    }
    bool can_archive_on_attention_stream() const {
#ifdef SOLID_HAVE_CUDA_SELECTION
        return cuda_device_>=0 && native_;
#else
        return false;
#endif
    }
    void * cuda_compute_stream() const {
#ifdef SOLID_HAVE_CUDA_SELECTION
        return solid_cuda_queue(backend_);
#else
        return nullptr;
#endif
    }
    // 把当前新 KV 从 GPU 下载到归档缓冲；reuse_attention 控制是否复用 attention 完成证明。
    void start_archive(const std::vector<std::uint32_t> & slots,std::uint64_t position,ggml_tensor * source=nullptr,bool reuse_attention=false,
                       std::uint32_t layer=UINT32_MAX) {
        if (archive_pending_ || (!source && (slots.size()!=geometry_.cache_heads() || reuse_attention))) throw std::logic_error("invalid KV archive frontier");
        auto * archive_backend=source?backend_:copy_backend_;
        auto * device=ggml_backend_get_device(archive_backend);
        const auto row_bytes=static_cast<std::size_t>(2*geometry_.cache_width())*sizeof(Half);
        const auto bytes=row_bytes*geometry_.cache_heads();
        if (source && (source->type!=GGML_TYPE_F16 || !ggml_is_contiguous(source) || ggml_nbytes(source)!=bytes))
            throw std::invalid_argument("KV archive requires a contiguous current FP16 row");
        allocate_archive_buffer(archive_backend);
#ifdef SOLID_HAVE_SYCL
        if (!sycl_copy_)
#endif
            if (!reuse_attention) archive_event_=device?ggml_backend_event_new(device):nullptr;
        archive_pending_=true;
        archive_on_compute_=source!=nullptr;
        archive_shares_attention_=reuse_attention;
        try {
            // 主机条只标记提交；实际 D2H 起止由 Nsight 按 CUDA 关联号投影到 GPU Memory 行。
            trace::Scope submission("GPU->CPU Store submit",layer,position);
            auto * output=static_cast<unsigned char *>(ggml_backend_buffer_get_base(archive_buffer_.get()));
            if (source) {
                // The packed projection is already ready and contiguous across heads.
                // Queue one download before the compute stream waits for the KV bank.
                ggml_backend_tensor_get_async(backend_,source,output,0,bytes);

                if (archive_event_) ggml_backend_event_record(archive_event_,archive_backend);
                else if (!reuse_attention) ggml_backend_synchronize(archive_backend);
                return;
            }
            for (std::size_t h=0;h<slots.size();++h) {
                if (slots[h]/per_head_!=h) throw std::logic_error("KV archive slot belongs to the wrong head");
                const auto token=(slots[h]%per_head_)*geometry_.block_tokens+position%geometry_.block_tokens;
                for (std::size_t plane=0;plane<planes();++plane) {
                    const auto offset=h*tensor_->nb[2]+token*tensor_->nb[1]+plane*tensor_->nb[3];
                    const auto bytes=row_bytes/planes();
#ifdef SOLID_HAVE_SYCL
                    if (sycl_copy_) sycl_copy_->copy(output+h*row_bytes+plane*bytes,static_cast<const unsigned char *>(tensor_->data)+offset,bytes);
                    else
#endif
                        ggml_backend_tensor_get_async(copy_backend_,tensor_,output+h*row_bytes+plane*bytes,offset,bytes);
                }
            }

#ifdef SOLID_HAVE_SYCL
            if (sycl_copy_) archive_sycl_=sycl_copy_->fence();
            else
#endif
            if (archive_event_) ggml_backend_event_record(archive_event_,copy_backend_);
            else ggml_backend_synchronize(copy_backend_);
        } catch (...) {
            if (archive_on_compute_) synchronize_compute();
            else drain();
            clear_archive();
            throw;
        }
    }
    // 确认 D2H 已完成并收取新 KV，随后由会话追加到逐层写缓冲。
    std::vector<Half> finish_archive(bool compute_complete) {
        if (!archive_pending_ || archive_shares_attention_!=compute_complete) throw std::logic_error("missing KV archive completion proof");
        if (compute_complete) ++stats_.archive_attention_reuses;
        else ++stats_.archive_separate_completions;
#ifdef SOLID_HAVE_SYCL
        if (archive_sycl_) archive_sycl_->wait();
#endif
        if (archive_event_) ggml_backend_event_synchronize(archive_event_);
        const auto * data=static_cast<const Half *>(ggml_backend_buffer_get_base(archive_buffer_.get()));
        clear_archive();
        return {data,data+static_cast<std::size_t>(geometry_.heads)*2*geometry_.dimension};
    }
    // The caller must already have drained the stream carrying the archive.
    void clear_archive() {
#ifdef SOLID_HAVE_SYCL
        archive_sycl_.reset();
#endif
        if (archive_event_) ggml_backend_event_free(archive_event_);
        archive_event_=nullptr;
        archive_pending_=false;
        archive_on_compute_=false;
        archive_shares_attention_=false;
    }
    void synchronize_compute() { ggml_backend_synchronize(backend_); ++stats_.backend_compute_waits; }
    ScheduleStats stats() const { return stats_; }
    std::uint64_t resident_bytes() const override { return ggml_backend_buffer_get_size(buffer_.get()); }
    bool shared_memory() const override { return shared_; }
    bool aliases_host_slots() const override { return shared_; }
    bool binds_host_slots() const override { return shared_ || staging_!=nullptr; }
    bool defer_prefetch_slots() const override { return shared_ || fixed_groups_; }
    std::shared_ptr<void> host_storage_owner() const override { return shared_?buffer_:staging_; }
    Half * host_slot_storage(std::uint32_t slot) const override {
        if (shared_) return shared_slot(slot);
        if (!staging_ || slot>=static_cast<std::uint64_t>(geometry_.cache_heads())*per_head_) throw std::out_of_range("pinned KV slot");
        const auto elements=static_cast<std::size_t>(geometry_.block_tokens)*2*geometry_.cache_width();
        return static_cast<Half *>(ggml_backend_buffer_get_base(staging_.get()))+slot*elements;
    }
    Half * shared_slot(std::uint32_t slot) const {
        if (!shared_ || slot>=static_cast<std::uint64_t>(geometry_.cache_heads())*per_head_) throw std::out_of_range("shared KV slot");
        const auto offset=(slot/per_head_)*tensor_->nb[2]+(slot%per_head_)*geometry_.block_tokens*tensor_->nb[1];
        return reinterpret_cast<Half *>(static_cast<unsigned char *>(tensor_->data)+offset);
    }
    ggml_tensor * tensor() const { return tensor_; }
private:
    void allocate_archive_buffer(ggml_backend_t backend=nullptr) {
        if (archive_buffer_) return;
        if (!backend) backend=backend_;
        auto * device=ggml_backend_get_device(backend);
        auto * type=device?ggml_backend_dev_host_buffer_type(device):nullptr;
        if (!type) type=ggml_backend_get_default_buffer_type(copy_backend_);
        if (!ggml_backend_buft_is_host(type)) throw std::runtime_error("KV archive needs host-accessible storage");
        const auto bytes=static_cast<std::size_t>(geometry_.heads)*2*geometry_.dimension*sizeof(Half);
        archive_buffer_.reset(ggml_backend_buft_alloc_buffer(type,bytes));
        if (!archive_buffer_) throw std::runtime_error("KV archive allocation failed");
        stats_.staging_bytes+=ggml_backend_buffer_get_size(archive_buffer_.get());
    }
    std::size_t planes() const { return geometry_.layout==KvLayout::interleaved?1:2; }
    std::size_t slot_offset(std::uint32_t slot,std::size_t plane) const {
        return (slot/per_head_)*tensor_->nb[2]+(slot%per_head_)*geometry_.block_tokens*tensor_->nb[1]+plane*tensor_->nb[3];
    }
    const void * stage_host(std::uint32_t,std::size_t,const void * source,std::size_t bytes) {
        if (!staging_) return source;
        const auto begin=reinterpret_cast<std::uintptr_t>(ggml_backend_buffer_get_base(staging_.get()));
        const auto address=reinterpret_cast<std::uintptr_t>(source);
        const auto size=ggml_backend_buffer_get_size(staging_.get());
        if (address<begin || address-begin>size || bytes>size-(address-begin)) throw std::logic_error("KV source is outside its pinned I/O bank");
        return source;
    }
    ggml_tensor row_tensor(const ggml_tensor & source,void * data) const {
        auto row=source; row.type=GGML_TYPE_F16; row.op=GGML_OP_NONE; row.flags=0;
        row.buffer=source.view_src?source.view_src->buffer:source.buffer;
        row.view_src=nullptr; row.view_offs=0; row.data=data; row.extra=nullptr;
        for (auto & input:row.src) input=nullptr;
        row.ne[0]=2*geometry_.cache_width()/planes();
        for (int i=1;i<GGML_MAX_DIMS;++i) row.ne[i]=1;
        row.nb[0]=sizeof(Half);
        for (int i=1;i<GGML_MAX_DIMS;++i) row.nb[i]=static_cast<std::size_t>(row.ne[0])*sizeof(Half);
        return row;
    }
    ggml_backend_t backend_;
    KvGeometry geometry_;
    std::uint32_t per_head_;
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> copy_owner_{nullptr, ggml_backend_free};
    ggml_backend_t copy_backend_ = nullptr;
#ifdef SOLID_HAVE_CUDA_SELECTION
    int cuda_device_=-1;
#endif
#ifdef SOLID_HAVE_SYCL
    std::unique_ptr<SyclCopyQueue> sycl_copy_;
    std::unique_ptr<SyclCopyEvent> archive_sycl_;
#endif
    std::shared_ptr<ggml_backend_buffer> staging_;
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> archive_buffer_{nullptr, ggml_backend_buffer_free};
    ggml_backend_event_t archive_event_=nullptr;
    bool archive_pending_=false;
    bool archive_on_compute_=false;
    bool archive_shares_attention_=false;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> context_{nullptr, ggml_free};
    std::shared_ptr<ggml_backend_buffer> buffer_;
    ggml_tensor * tensor_ = nullptr;
    bool shared_ = false;
    std::map<std::uint64_t, CopyRecord> events_;
    ggml_tensor * current_source_=nullptr;
    std::uint64_t next_ = 1;
    std::uint64_t completed_through_ = 0;
    std::uint64_t compute_dependency_ticket_ = 0;
    ScheduleStats stats_;
    AttentionEvents * native_;
    bool fixed_groups_;
};
}
namespace {
enum Task : std::uint32_t { q_ready, q_d2h, select_task, kv_projection, kv_d2h, miss_read, history_h2d,
                           append, current_h2d, attention, store_task, next_prefetch, task_count };
std::vector<TaskSpec> layer_task_specs(ScheduleMode mode,bool archive,bool single_layer,bool shared_archive,bool projected_archive) {
    const bool serial=mode==ScheduleMode::naive;
    std::vector<TaskSpec> specs={
        {"q_gpu_ready",TaskResource::gpu,{},1},
        {"q_d2h_ready",TaskResource::d2h,{q_ready},1},
        {serial?"selection_ready":"selection",TaskResource::host,
            serial?std::vector<std::uint32_t>{append,q_d2h}:std::vector<std::uint32_t>{q_d2h},1},
        {"kv_projection_to_host",TaskResource::gpu,serial?std::vector<std::uint32_t>{}:std::vector<std::uint32_t>{select_task},1},
        {"kv_d2h_ready",TaskResource::d2h,{kv_projection},1},
        {"miss_read_and_reconcile",TaskResource::ssd,{select_task},1},
        {"history_h2d",TaskResource::h2d,
            {miss_read},1},
        {serial?"append_and_selection":"append_current_kv",TaskResource::host,
            serial?std::vector<std::uint32_t>{kv_d2h}:std::vector<std::uint32_t>{kv_d2h,select_task},1},
        {"current_h2d",TaskResource::h2d,{append},1},
        {"attention_until_boundary",TaskResource::gpu,serial?std::vector<std::uint32_t>{current_h2d,history_h2d}:std::vector<std::uint32_t>{current_h2d},1},
        {"buffered_ssd_store",TaskResource::ssd,
            serial?std::vector<std::uint32_t>{append}:std::vector<std::uint32_t>{attention,append},1},
        {"next_layer_prefetch",TaskResource::ssd,
            serial?std::vector<std::uint32_t>{attention}:std::vector<std::uint32_t>{},1},
    };
    if (archive) {
        if (!projected_archive) specs[kv_d2h].predecessors={current_h2d};
        specs[append].predecessors={kv_d2h};
        specs[current_h2d].predecessors={kv_projection,miss_read};
        if (!serial) specs[current_h2d].predecessors.push_back(history_h2d);
        if (shared_archive) {
            if (!serial) {
                specs[current_h2d].predecessors.pop_back();
                specs[attention].predecessors.push_back(history_h2d);
            }
        }
        if (single_layer) specs[next_prefetch].predecessors.push_back(append);
    }
    return specs;
}
struct FrameTasks {
    std::uint64_t id=0;
    std::uint32_t layer=0;
    std::uint64_t position=0;
    std::array<std::uint32_t,task_count> tasks{};
    std::uint32_t block_reads_ready=UINT32_MAX,block_h2d_ready=UINT32_MAX;
};
// 局部图保留本层完成状态；连续图只保存未完成任务，按 Algorithm 1 选择就绪任务。
class LayerDag {
public:
    LayerDag(std::vector<TaskSpec> specs,TaskDag * continuous,const std::array<std::uint32_t,task_count> & tasks,
             ScheduleTrace & trace,std::uint64_t frame,std::uint32_t layer,std::uint64_t position,ScheduleMode mode) :
        local_(std::move(specs),&trace,frame,layer,position,mode),continuous_(continuous),tasks_(tasks) {}
    void start(std::uint32_t id,std::uint64_t now,const std::string & proof={}) {
        local_.start(id,now,proof); if (continuous_) continuous_->start(tasks_[id],now,proof);
    }
    void complete(std::uint32_t id,std::uint64_t now,const std::string & proof={},std::optional<std::uint64_t> device_ns={}) {
        local_.complete(id,now,proof,device_ns); if (continuous_) continuous_->complete(tasks_[id],now,proof,device_ns);
    }
    void fence(const std::vector<std::uint32_t> & covered,std::uint64_t now,const std::string & proof) {
        local_.fence(covered,now,proof);
        if (continuous_) {
            std::vector<std::uint32_t> mapped; mapped.reserve(covered.size());
            for (const auto id:covered) mapped.push_back(tasks_[id]);
            continuous_->fence(mapped,now,proof);
        }
    }
    std::vector<std::uint32_t> ready(const std::vector<std::uint32_t> & candidates={}) const {
        if (!continuous_ || candidates.empty()) return local_.ready(candidates);
        std::vector<std::uint32_t> mapped;
        mapped.reserve(candidates.size());
        for (const auto id:candidates) mapped.push_back(tasks_[id]);
        const auto ordered=continuous_->ready(mapped);
        std::vector<std::uint32_t> result;
        result.reserve(ordered.size());
        for (const auto id:ordered) {
            const auto found=std::lower_bound(tasks_.begin(),tasks_.end(),id);
            if (found!=tasks_.end() && *found==id) result.push_back(static_cast<std::uint32_t>(found-tasks_.begin()));
        }
        return result;
    }
    TaskSnapshot snapshot(std::uint32_t id) const { return local_.snapshot(id); }
    void abort(std::uint64_t now) { local_.abort(now); if (continuous_) continuous_->abort(now); }
    bool finished() const { return local_.finished(); }
    std::size_t size() const { return local_.size(); }
private:
    TaskDag local_;
    TaskDag * continuous_;
    std::array<std::uint32_t,task_count> tasks_;
};
// 一次“层、token”的调度状态，保存依赖、选块、归档与 attention 的完成证明。
struct LayerWork {
    std::uint32_t layer;
    std::uint64_t position;
    std::vector<float> query;
    std::vector<HeadSelection> selection;
    std::vector<SlotLease> history;
    LayerDag dag;
    FrameTasks frame;
    // 主机观察的 KV 装入、等待与 attention 完成确认；GPU 执行看设备时间线。
    trace::Range kv_pipeline_span;
    std::shared_ptr<BlockStage> blocks;
    std::shared_ptr<const StoreReceipt> store;
    bool counted = false;
    bool consumed = false;
    bool direct = false;
    bool deferred_archive;
    bool archive_at_attention;
    bool archive_from_projection;
    LayerWork(std::uint32_t layer,std::uint64_t position,ScheduleMode mode,ScheduleTrace & trace,const FrameTasks & frame,
              TaskDag * continuous,bool archive,bool single_layer,bool shared_archive,bool projected_archive) :
        layer(layer),position(position),dag(layer_task_specs(mode,archive,single_layer,shared_archive,projected_archive),
            continuous,frame.tasks,trace,frame.id,layer,position,mode),frame(frame),
        deferred_archive(archive),archive_at_attention(shared_archive),archive_from_projection(projected_archive) {}
};
}
struct GgmlPrefetch::Impl {
    AttentionSession & session;
    ggml_backend_t backend;
    ScheduleMode mode;
    const bool per_completion_uploads;
    TaskWorker worker;
    mutable std::mutex mutex;
    ScheduleTrace trace;
    ScheduleTrace continuous_trace;
    ScheduleTrace block_trace;
    std::unique_ptr<AttentionEvents> events;
    GgmlTransport transport;
    DeviceCache device;
    ScheduleStats totals;
    std::shared_ptr<LayerWork> work;
    std::deque<std::shared_ptr<LayerWork>> storing;
    std::unique_ptr<TaskDag> schedule_;
    struct PendingPrediction {
        std::uint32_t layer=0;
        std::uint64_t position=0;
        FrameTasks frame;
        std::shared_ptr<LayerWork> work;
        bool reads_complete = false;
    };
    std::optional<PendingPrediction> prediction;
    std::uint64_t sequence = 0;
    bool quiesced = true;
    std::atomic<std::uint64_t> released_epoch{0};
    Impl(AttentionSession & s, ggml_backend_t backend, const std::filesystem::path & residency, ScheduleMode mode,
        const std::filesystem::path & schedule,int cpu,std::unique_ptr<AttentionEvents> supplied,bool share_host_cache,bool coalesce_uploads,bool per_completion) :
        session(s), backend(backend), mode(mode), per_completion_uploads(per_completion), worker(cpu,"sa.coordinator"), trace(schedule),
        continuous_trace(schedule.empty()?std::filesystem::path{}:schedule.parent_path()/(schedule.stem().string()+".continuous"+schedule.extension().string())),
        block_trace(schedule.empty()?std::filesystem::path{}:
            schedule.parent_path()/(schedule.stem().string()+".blocks"+schedule.extension().string())),
        events(attention_events(s,backend,mode,std::move(supplied))),
        transport(backend, s.geometry(), s.prefetcher().slots_per_head(), mode,events.get(),share_host_cache,coalesce_uploads),
        device(s.prefetcher(), s.geometry(), s.query_heads(), transport, residency) {
        if (per_completion && (coalesce_uploads || mode==ScheduleMode::naive)) throw std::invalid_argument("invalid per-completion upload schedule");
        schedule_=std::make_unique<TaskDag>(std::vector<TaskSpec>{{"decoder_start",TaskResource::gpu,{},1}},
            &continuous_trace,0,0,0,mode,true);
        schedule_->start(0,trace.now(),"initial_frame"); schedule_->complete(0,trace.now(),"initial_frame");
        totals.per_completion_uploads=per_completion;
        totals.coordinator_cpu=cpu; totals.completion_backend=events?events->name():"graph_boundaries";
    }
    std::shared_ptr<LayerWork> new_work(std::uint32_t layer, std::uint64_t position,bool direct=false,
                                        bool deferred_archive=true,std::optional<std::uint64_t> query_ready={}) {
        if (work && work->dag.snapshot(attention).state != TaskState::complete) throw std::logic_error("new layer started before previous attention completion");
        if (sequence == UINT64_MAX) throw std::overflow_error("schedule frame identity exhausted");
        const bool archive=direct && deferred_archive && mode!=ScheduleMode::naive;
        const bool shared_archive=archive && mode==ScheduleMode::sync_reuse && transport.can_archive_on_attention_stream();
        auto local=layer_task_specs(mode,archive,session.geometry().layers==1,shared_archive,archive);
        // naive 无连续 DAG：串行调度只看局部图，不构建跨层 CP/LST，也不参与就绪排序。
        const bool continuous=mode!=ScheduleMode::naive;
        const auto base=continuous?schedule_->next_id():0;
        FrameTasks frame; frame.id=++sequence; frame.layer=layer; frame.position=position;
        for (std::uint32_t i=0;i<task_count;++i) frame.tasks[i]=base+i;
        frame.block_reads_ready=base+task_count; frame.block_h2d_ready=base+task_count+1;
        if (continuous) {
            for (auto & spec:local) for (auto & before:spec.predecessors) before=frame.tasks[before];
            // 已完成的上一层及上一 token 节点已删除，不再加入新任务的前驱。
            // 块级 READ/H2D 前沿进入连续 CP/LST；局部图仍保留原有微任务边。
            local[attention].predecessors.push_back(frame.block_h2d_ready);
            // 正式选择对账后已确定本帧必须保留的 host blocks，其余槽位可以
            // 立即回收给下一层预测读；无需等待本帧 H2D 或 attention 完成。
            local[next_prefetch].predecessors.push_back(frame.block_reads_ready);
            std::vector<std::uint32_t> read_predecessors{frame.tasks[select_task]};
            if (prediction && prediction->layer==layer && prediction->position==position &&
                schedule_->has_task(prediction->frame.tasks[next_prefetch]))
                read_predecessors.push_back(prediction->frame.tasks[next_prefetch]);
            local.push_back({"block_reads_ready",TaskResource::ssd,std::move(read_predecessors),1});
            local.push_back({"block_h2d_ready",TaskResource::h2d,{frame.block_reads_ready},1});
            schedule_->append_many(std::move(local),frame.id,layer,position);
        }
        auto created = std::make_shared<LayerWork>(layer, position, mode, trace, frame,
            continuous?schedule_.get():nullptr, archive,
            session.geometry().layers==1,shared_archive,archive);
        work = std::move(created);
        // 异步选块可先于建图提交；Q 前沿沿用实际观察时间，不能后移到构图结束。
        const auto time=query_ready?*query_ready:trace.now();
        work->dag.fence({q_ready,q_d2h},time,direct?"query_device_input_ready":"query_download_complete");
        return work;
    }
    void finish_frame(const std::shared_ptr<LayerWork> & finished) {
        const auto & work = finished;
        if (work->counted) return;
        if (!work->dag.finished()) throw std::logic_error("layer completed with unfinished microtasks");
        work->counted = true;
        ++totals.frames; totals.tasks += work->dag.size();
        if (work->blocks) { ++totals.block_frames; totals.block_tasks+=work->blocks->task_count(); }
    }
    void observe_stores() {
        for (auto it = storing.begin(); it != storing.end();) {
            auto & frame = *it;
            if (!frame->store->complete) { ++it; continue; }
            frame->dag.complete(store_task, trace.now(), "original_write_complete");
            if (frame->dag.finished()) finish_frame(frame);
            it = storing.erase(it);
        }
    }
    void start_store(const std::shared_ptr<LayerWork> & frame) {
        frame->dag.start(store_task, trace.now());
        frame->store = session.prefetcher().store_full_layer(frame->layer);
        if (frame->store) storing.push_back(frame);
        else frame->dag.complete(store_task, trace.now(), "buffered_or_synchronous_store");
    }
    void next_layer(const std::shared_ptr<LayerWork> & current) {
        if (current->dag.snapshot(next_prefetch).state!=TaskState::pending) return;
        const auto next = current->layer + 1 < session.geometry().layers ? current->layer + 1 : 0;
        const auto position = next ? current->position : current->position + 1;
        current->dag.start(next_prefetch, trace.now());
        if (position<session.geometry().capacity_tokens) {
            std::vector<BlockIdentity> retained;
            retained.reserve(current->history.size());
            for (const auto & lease:current->history) retained.push_back(lease.identity);
            begin_prediction(next, position,retained);
            prediction=PendingPrediction{next,position,current->frame,current,false};
        } else current->dag.complete(next_prefetch,trace.now(),"context_capacity_reached");
    }
    void complete_prediction_reads() {
        if (!prediction || prediction->reads_complete || session.prefetcher().pending_reads()) return;
        prediction->reads_complete=true;
        prediction->work->dag.complete(next_prefetch,trace.now(),"prediction_reads_complete");
        if (prediction->work->dag.finished()) finish_frame(prediction->work);
    }
    void finish_prediction(std::uint32_t layer,std::uint64_t position,const char * proof="prediction_reads_reconciled") {
        if (!prediction || prediction->layer!=layer || prediction->position!=position) return;
        auto pending=std::move(*prediction); prediction.reset();
        if (!pending.reads_complete) {
            pending.work->dag.complete(next_prefetch,trace.now(),proof);
            if (pending.work->dag.finished()) finish_frame(pending.work);
        }
    }
    // 启动下一层推测性 SSD 读取，读好的块随后按可用槽位推进上传。
    void begin_prediction(std::uint32_t layer, std::uint64_t position,const std::vector<BlockIdentity> & retained={}) {
        if (mode==ScheduleMode::naive && session.prefetcher().active_frame(layer,position)) return;
        session.begin_prefetch(layer, position,retained);
        observe_stores();
        if (mode==ScheduleMode::naive) {
            quiesced=false;
            // 保留与 Q/KV 投影的粗粒度并行；读盘与上传之间保持整批边界。
            worker.submit([this] {
                std::lock_guard<std::mutex> lock(mutex);
                session.prefetcher().wait_reads();
                observe_stores();
                device.prefetch_ready();
                device.wait_transfers();
            });
        }
    }
    void finish_archive(const std::shared_ptr<LayerWork> & frame) {
        const auto kv=transport.finish_archive(frame->archive_at_attention);
        frame->dag.complete(kv_d2h,trace.now(),
            frame->archive_at_attention?"kv_archive_attention_complete":frame->archive_from_projection?
                "kv_projection_archive_complete":"kv_archive_copy_complete");
        frame->dag.start(append,trace.now());
        session.archive_device_kv(frame->layer,frame->position,kv);
        frame->dag.complete(append,trace.now());
    }
    void finish_attention_release(const std::shared_ptr<LayerWork> & finished,const std::function<void()> & before_upload,
                                  bool drain_followup=true) {
        trace::Scope phase("CPU Schedule Next Prefetch",finished->layer,finished->position);
        if (mode==ScheduleMode::naive) {
            complete_prediction_reads();
            if (finished->dag.finished()) finish_frame(finished);
            return;
        }
        if (drain_followup) {
            const bool has_prediction = finished->layer + 1 < session.geometry().layers ||
                finished->position + 1 < session.geometry().capacity_tokens;
            if (!has_prediction) {
                session.prefetcher().poll();
                device.reap_transfers();
                observe_stores();
            } else if (per_completion_uploads) {
                device.prefetch_ready(before_upload,true);
                session.prefetcher().poll(false,[&](const SlotLease & lease) {
                    device.stage_ready_completion(lease,{},before_upload);
                },1);
                device.reap_transfers();
                observe_stores();
            } else {
                session.prefetcher().poll(false,{},1);
                observe_stores();
                device.prefetch_ready(before_upload);
            }
        }
        complete_prediction_reads();
        if (finished->dag.finished()) finish_frame(finished);
    }
    void release_attention(const char * proof,const std::function<void()> & before_upload={},
                           bool defer_followup=false,bool drain_followup=true) {
        if (!device.attention_pending()) return;
        if (work->archive_at_attention) {
            // The compute stream already waited on these upload events. Its
            // completion proof therefore acknowledges their tickets before the
            // attention leases are released, without another host-side wait.
            transport.acknowledge_compute_dependency();
        }
        if (device.attention_complete(device.attention_epoch(),work->archive_at_attention)) {
            const auto completed=trace.now();
            ++totals.attention_receipts;
            const std::string_view source(proof);
            if (source=="attention_device_event" || source=="attention_device_event_untimed") ++totals.attention_device_receipts;
            else if (source=="query_dependency_reuse") ++totals.attention_query_receipts;
            else if (source=="process_synchronize_reuse") ++totals.attention_process_receipts;
            else if (source=="attention_dependency_reuse") ++totals.attention_boundary_receipts;
            else if (source=="attention_backend_complete") ++totals.attention_backend_receipts;
            else if (source=="explicit_fallback") ++totals.attention_explicit_receipts;
            work->dag.complete(attention, completed, proof);
            work->kv_pipeline_span.finish();
            // Publish the attention receipt before any non-critical archive or
            // SSD write wait. The next Q frontier still joins this worker.
            released_epoch.store(device.attention_epoch(), std::memory_order_release);
            worker.notify_progress();
            const auto dispatch_frontier=[&] {
                for (const auto id:work->dag.ready({store_task,next_prefetch})) {
                    if (id==store_task) start_store(work);
                    else if (id==next_prefetch) next_layer(work);
                }
            };
            // Figure 11(c): Store and next-layer prefetch share the attention
            // frontier. Store also waits for the current KV append, so the
            // critical speculative READ is dispatched before archive cleanup.
            dispatch_frontier();
            if ((work->archive_at_attention || work->archive_from_projection) &&
                work->dag.snapshot(kv_d2h).state!=TaskState::complete) finish_archive(work);
            dispatch_frontier();
            if (work->archive_at_attention) device.reap_transfers();
            if (defer_followup) {
                ++totals.worker_jobs;
                worker.submit([this,finished=work,before_upload] {
                    std::lock_guard<std::mutex> lock(mutex);
                    finish_attention_release(finished,before_upload);
                });
            } else finish_attention_release(work,before_upload,drain_followup);
        }
    }
    // 协调线程等待计算完成通知，同时收取 I/O 回执、推进可执行的上传。
    void progress_after_attention(const std::shared_ptr<LayerWork> & current,std::uint64_t epoch) {
        if (!events) return;
        if (current->archive_at_attention) {
            // SR already made the compute stream wait on the final upload
            // event. Only OL needs a host-side history-ready receipt here.
            device.reap_transfers();
            if (mode!=ScheduleMode::sync_reuse) {
                trace::Scope phase("CPU Wait KV Upload",current->layer,current->position);
                device.wait_history_ready();
            }
        }
        bool released=false;
        auto & host=session.prefetcher();
        const auto before_upload=[this,epoch] {
            if (!events->handoff_seen(epoch) && !events->stopped()) ++totals.uploads_before_boundary;
        };
        while (!events->stopped()) {
            // Clear notifications before inspecting queues/state. A producer
            // arriving after these checks leaves a counter for the next wait.
            events->acknowledge();
            if (!released) if (const auto receipt=events->poll(current->layer,epoch)) {
                const char * proof;
                if (receipt->proof==AttentionProof::device_signal) {
                    proof="attention_device_event_untimed";
                } else if (mode==ScheduleMode::sync_reuse) {
                    if (receipt->proof==AttentionProof::query_boundary) proof="query_dependency_reuse";
                    else if (receipt->proof==AttentionProof::process_boundary) proof="process_synchronize_reuse";
                    else proof="attention_dependency_reuse";
                } else {
                    transport.synchronize_compute();
                    events->retire_after_sync();
                    proof="explicit_fallback";
                }
                release_attention(proof,before_upload,false,false);
                released=true;
            }
            // Completion and the formal Q handoff are critical frontiers;
            // service them before draining the speculative I/O backlog.
            if (released && events->handoff_seen(epoch)) return;
        const bool has_prediction = current->layer + 1 < session.geometry().layers ||
            current->position + 1 < session.geometry().capacity_tokens;
        const Prefetcher::ReadyBlock upload_ready=per_completion_uploads && released && has_prediction ?
                Prefetcher::ReadyBlock{[&](const SlotLease & lease) { device.stage_ready_completion(lease,{},before_upload); }} : Prefetcher::ReadyBlock{};
            {
                host.poll(false,upload_ready,1);
            }
            if (per_completion_uploads && released) device.reap_transfers();
            observe_stores();
            if (released) {
                // Give formal correction the coordinator as soon as its query
                // reaches the CPU. Remaining predicted SSD jobs stay queued.
                if (events->handoff_seen(epoch)) return;
                if ((host.pending_reads() || host.pending_stores()) && host.completion_handle()<0) {
                    host.poll(true,upload_ready,1);
                    observe_stores();
                }
                if (has_prediction && !per_completion_uploads) device.prefetch_ready(before_upload);
                if (!host.pending_reads() && !host.pending_stores()) {
                    device.reap_transfers();
                    return;
                }
            }
#ifdef __linux__
            pollfd descriptors[2]={{events->completion_handle(),POLLIN,0},{host.completion_handle(),POLLIN,0}};
            int status;
            do { status=::poll(descriptors,2,10); } while (status<0 && errno==EINTR);
            if (status<0) throw std::system_error(errno,std::generic_category(),"wait for attention or prefetch completion");
            for (const auto & descriptor:descriptors) if (descriptor.revents&(POLLERR|POLLHUP|POLLNVAL)) throw std::runtime_error("device completion notification failed");
#else
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
#endif
        }
    }
};
GgmlPrefetch::GgmlPrefetch(AttentionSession & session, ggml_backend_t backend, const std::filesystem::path & trace,
                          ScheduleMode mode, const std::filesystem::path & schedule_trace,int cpu,std::unique_ptr<AttentionEvents> events,bool share_host_cache,bool coalesce_uploads,bool per_completion_uploads) :
    impl_(std::make_unique<Impl>(session, backend, trace, mode, schedule_trace,cpu,std::move(events),share_host_cache,coalesce_uploads,per_completion_uploads)) {}
GgmlPrefetch::~GgmlPrefetch() { if (!impl_->quiesced) { try { quiesce(); } catch (...) {} } }
ggml_tensor * GgmlPrefetch::tensor() const { return impl_->transport.tensor(); }
std::uint32_t GgmlPrefetch::tokens_per_head() const { return impl_->device.tokens_per_head(); }
std::uint64_t GgmlPrefetch::attention_epoch() const { return impl_->device.attention_epoch(); }
bool GgmlPrefetch::early_enabled() const { return impl_->mode != ScheduleMode::naive; }
bool GgmlPrefetch::reuses_sync() const { return impl_->mode == ScheduleMode::sync_reuse; }
StreamCompletionToken * GgmlPrefetch::completion_token(std::uint32_t layer) const { return impl_->events?impl_->events->token(layer):nullptr; }
bool GgmlPrefetch::completion_host_marker() const { return impl_->events && impl_->events->host_marker(); }
void GgmlPrefetch::begin_prefetch(std::uint32_t layer, std::uint64_t position) {
    impl_->worker.join();
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->begin_prediction(layer, position);
}
void GgmlPrefetch::wait_naive_prefetch() {
    if (early_enabled()) throw std::logic_error("naive prefetch boundary outside naive schedule");
    impl_->worker.join();
}
void GgmlPrefetch::select_early(std::uint32_t layer, std::uint64_t position, const std::vector<float> & query, bool covers) {
    select_impl(layer, position, query, nullptr, covers);
}
std::optional<DeviceMemory> GgmlPrefetch::direct_memory() const {
    const auto memory = impl_->session.direct_memory();
    if (!memory) return {};
    if (*memory == DeviceMemory::host_emulator && ggml_backend_dev_type(ggml_backend_get_device(impl_->backend)) == GGML_BACKEND_DEVICE_TYPE_CPU) return memory;
#ifdef SOLID_HAVE_CUDA_SELECTION
    if (*memory == DeviceMemory::cuda && ggml_backend_is_cuda(impl_->backend)) return memory;
#endif
#ifdef SOLID_HAVE_SYCL
    if (*memory == DeviceMemory::sycl && ggml_backend_is_sycl(impl_->backend)) return memory;
#endif
    return {};
}
void GgmlPrefetch::select_early_device(std::uint32_t layer, std::uint64_t position, DeviceQuery query, bool covers,
                                       bool deferred_archive) {
    select_impl(layer,position,{},&query,covers,false,deferred_archive);
}
void GgmlPrefetch::select_early_device_async(std::uint32_t layer,std::uint64_t position,DeviceQuery query,bool covers,
                                            bool deferred_archive) {
    select_impl(layer, position, {}, &query, covers,true,deferred_archive);
}
// Q 前沿入口：启动选块，再把正式缺失块的读盘与上传交给常驻工作线程。
void GgmlPrefetch::select_impl(std::uint32_t layer, std::uint64_t position, const std::vector<float> & query, const DeviceQuery * device,
                                bool covers,bool asynchronous,bool deferred_archive) {
    if (!early_enabled()) throw std::logic_error("early selection is disabled");
    if (device) {
        const auto memory=direct_memory();
        if (!memory || device->memory!=*memory) throw std::invalid_argument("device selection backend mismatch");
    }
    if (impl_->events) {
        if (covers && reuses_sync()) impl_->events->boundary(AttentionProof::query_boundary);
        else if (covers) impl_->events->handoff();
        else if (!covers) impl_->events->stop();
    }
    impl_->worker.join();
    std::unique_lock<std::mutex> lock(impl_->mutex);
    impl_->quiesced = false;
    if (impl_->device.attention_pending()) {
        if (reuses_sync() && covers) impl_->release_attention("query_dependency_reuse");
        else {
            impl_->transport.synchronize_compute();
            if (impl_->events) impl_->events->retire_after_sync();
            impl_->release_attention("explicit_fallback");
        }
    }
    // Q 完成后立即提交 CUDA 选块；连续 DAG 更新和预测规划不能让 GPU 空闲。
    const auto query_ready=impl_->trace.now();
    const bool submitted = asynchronous && device && device->memory == DeviceMemory::cuda;
    std::optional<std::uint64_t> select_started;
    if (submitted) {
        select_started = query_ready;
        impl_->session.submit_before_kv_device(layer, position, *device);
    }
    if (!impl_->prediction || impl_->prediction->layer!=layer || impl_->prediction->position!=position) {
        impl_->begin_prediction(layer, position);
    }
    auto work = impl_->new_work(layer, position,device!=nullptr,deferred_archive,query_ready);
    work->query = query;
    work->direct = device != nullptr;
    if (submitted) work->dag.start(select_task, *select_started);
    if (!asynchronous) {
        work->dag.start(select_task,impl_->trace.now());
        work->selection=device?impl_->session.select_before_kv_device(layer,position,*device):
            impl_->session.select_before_kv(layer,position,query);
        ++impl_->totals.selection_receipts;
        work->dag.complete(select_task,impl_->trace.now());
        work->dag.start(kv_projection, impl_->trace.now());
    }
    const auto device_query=device && asynchronous?std::optional<DeviceQuery>{*device}:std::nullopt;
    ++impl_->totals.worker_jobs;
    impl_->worker.submit([this, work, device_query, asynchronous, submitted] {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        // Q is producer-complete. The graph retains its device allocation
        // through the KV and mask nodes while selection uses its own queue.
        if (asynchronous) {
            if (!submitted) work->dag.start(select_task, impl_->trace.now());
            work->selection = submitted ? impl_->session.finish_before_kv_device() : device_query ?
                impl_->session.select_before_kv_device(work->layer,work->position,*device_query) :
                impl_->session.select_before_kv(work->layer,work->position,work->query);
            ++impl_->totals.selection_receipts;
            work->dag.complete(select_task, impl_->trace.now());
            impl_->worker.notify_progress();
        }
        // 保留完整 Prefetch→Load 边界，但在等待预测 SSD 回执时持续上传，
        // 不把尚未上传的预测尾部拖到整批读盘结束之后。
        impl_->device.finish_prefetch(impl_->per_completion_uploads);
        work->dag.start(miss_read, impl_->trace.now());
        const bool admit_before_stage = work->deferred_archive && !impl_->transport.aliases_host_slots();
        auto & host = impl_->session.prefetcher();
        // 下一层预测会切换活动帧；当前选择历史必须在切换前落盘。
        if (work->deferred_archive) host.remember_selection(work->layer,work->position,work->selection);
        bool copying=false;
        const auto begin_copy=[&] {
            // OL/SR 都等整批正式读完成，再提交 Load 上传。
            if (!copying) {
                work->dag.complete(miss_read,impl_->trace.now(),"all_formal_reads_complete");
                work->dag.start(history_h2d,impl_->trace.now());
                copying=true;
            }
        };
        auto leases = host.resolve_history(work->layer, work->position, work->selection,
            [&](const std::vector<BlockIdentity> & plan) { impl_->device.begin_stage(plan,
                work->direct?std::optional<CurrentBlock>{CurrentBlock{work->layer,work->position}}:std::optional<CurrentBlock>{}); },
            impl_->per_completion_uploads ? Prefetcher::ReadyBlock{[&](const SlotLease & lease) {
                begin_copy();
                impl_->device.stage_ready_completion(lease,work->blocks);
            }} : Prefetcher::ReadyBlock{},[&](const std::vector<BlockWork> & plan) {
                work->blocks=std::make_shared<BlockStage>(plan,&impl_->block_trace,impl_->sequence,work->layer,work->position,impl_->mode);
                return work->blocks;
            }, work->deferred_archive,impl_->per_completion_uploads ? Prefetcher::ReadyBatch{} : Prefetcher::ReadyBatch{[&](const std::vector<SlotLease> & ready) {
                begin_copy();
                impl_->device.stage_ready_batch(ready,work->blocks);
            }}, admit_before_stage,impl_->per_completion_uploads,true);
        if (work->deferred_archive) work->history = std::move(leases);
        else for (const auto & lease : leases) host.unpin(lease);
        if (!copying) work->dag.complete(miss_read, impl_->trace.now());
        impl_->finish_prediction(work->layer,work->position);
        impl_->schedule_->fence({work->frame.block_reads_ready},
            impl_->trace.now(),"block_reads_reconciled");
        if (!copying) work->dag.start(history_h2d, impl_->trace.now());
    });
    if (asynchronous) {
        lock.unlock();
        impl_->worker.wait_until([&] {
            return work->dag.snapshot(select_task).state == TaskState::complete;
        });
        const auto selected = work->dag.snapshot(select_task);
        work->dag.start(kv_projection, selected.end_ns, "selection_complete");
    }
}
std::vector<Half> GgmlPrefetch::decode(std::uint32_t layer, std::uint64_t position, const std::vector<float> & query,
                                      const std::vector<float> & keys, const std::vector<float> & values, bool packed) {
    return decode_impl(layer, position, query, keys, values, packed, nullptr, nullptr, nullptr, nullptr);
}
std::vector<Half> GgmlPrefetch::decode_half(std::uint32_t layer, std::uint64_t position, const std::vector<Half> & kv, DeviceKeys keys,
                                          std::optional<DeviceQuery> serial_query,ggml_tensor * source) {
    return decode_impl(layer, position, {}, {}, {}, true, &kv, &keys, serial_query?&*serial_query:nullptr,source);
}
std::vector<Half> GgmlPrefetch::decode_device(std::uint32_t layer,std::uint64_t position,DeviceKeys keys,ggml_tensor * source,std::vector<std::int32_t> * plan) {
    if (!source || !early_enabled()) throw std::invalid_argument("deferred KV requires a device source and an early query");
    return decode_impl(layer, position, {}, {}, {}, true, nullptr, &keys, nullptr, source,plan);
}
// 当前 KV 汇合点：收取历史工作、安装数据，并按 Naive/OL/SR 模式处理归档与等待。
std::vector<Half> GgmlPrefetch::decode_impl(std::uint32_t layer, std::uint64_t position, const std::vector<float> & query,
                                          const std::vector<float> & keys, const std::vector<float> & values, bool packed,
                                          const std::vector<Half> * half, const DeviceKeys * device, const DeviceQuery * serial_query,ggml_tensor * source,std::vector<std::int32_t> * plan) {
    trace::Range kv_pipeline_span("KV load + attention completion",layer,position);
    const auto current = impl_->work;
    const bool deferred = device && !half;
    if ((half && !device) || (device && (early_enabled() == (serial_query!=nullptr)))) {
        throw std::invalid_argument("device decode query frontier mismatch");
    }
    if (early_enabled()) {
        if (!current || current->layer != layer || current->position != position || current->consumed) throw std::logic_error("KV arrived without its early query");
        if (current->direct != (device != nullptr) || current->deferred_archive!=deferred) throw std::logic_error("KV memory does not match early query");
        if (deferred) current->dag.complete(kv_projection, impl_->trace.now(), "kv_device_ready");
        else current->dag.fence({kv_projection,kv_d2h}, impl_->trace.now(), "kv_download_complete");
    }
    if (early_enabled() && deferred && current->archive_from_projection) {
        // Figure 11(c): current KV download depends on KV projection,
        // independently of the selected historical blocks still loading.
        // Archive state belongs to this thread until the KV worker joins;
        // historical uploads use the separate copy backend and slot state.
        current->dag.start(kv_d2h,impl_->trace.now());
        impl_->transport.start_archive({},position,source,current->archive_at_attention,layer);
    }
    {
        trace::Scope wait("CPU Wait History KV", layer, position);
        impl_->worker.join();
    }
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->quiesced = false;
    auto work = current;
    if (!early_enabled()) {
        impl_->device.wait_transfers();
        work = impl_->new_work(layer, position,half!=nullptr);
        work->dag.fence({kv_projection,kv_d2h}, impl_->trace.now(), half?"serial_kv_fp16_download_complete":"serial_kv_download_complete");
        work->dag.start(append, impl_->trace.now());
        if (half) {
            work->selection = impl_->session.select_before_kv_device(layer,position,*serial_query);
            impl_->session.append_after_selection_half(layer,position,*half,*device);
        } else work->selection = impl_->session.select_decode(layer, position, query, keys, values, packed);
        work->dag.complete(append, impl_->trace.now());
        ++impl_->totals.selection_receipts;
        work->dag.fence({select_task}, impl_->trace.now(), "serial_selection_complete");
        work->dag.start(miss_read, impl_->trace.now());
    } else {
        if (!work->archive_at_attention) {
            if (reuses_sync()) impl_->device.wait_history_ready(); else impl_->device.wait_transfers();
            work->dag.complete(history_h2d, impl_->trace.now(), "historical_copy_complete");
        }
        if (deferred) impl_->session.stage_device_keys(layer,position,*device,
            work->archive_at_attention?impl_->transport.cuda_compute_stream():nullptr);
        else {
            work->dag.start(append, impl_->trace.now());
            if (half) impl_->session.append_after_selection_half(layer, position, *half, *device);
            else impl_->session.append_after_selection(layer, position, work->query, keys, values, packed);
            work->dag.complete(append, impl_->trace.now());
        }
    }
    work->kv_pipeline_span=std::move(kv_pipeline_span);
    auto & host = impl_->session.prefetcher();
    if (!deferred) work->history = host.resolve(layer, position, work->selection);
    if (!early_enabled()) {
        work->dag.complete(miss_read, impl_->trace.now());
        impl_->finish_prediction(work->layer,work->position);
        work->dag.start(history_h2d, impl_->trace.now());
        work->dag.start(current_h2d, impl_->trace.now());
    }
    std::vector<Half> mask;
    if (early_enabled()) work->dag.start(current_h2d, impl_->trace.now());
    const auto elements=deferred?static_cast<std::size_t>(ggml_nelements(source)):half?half->size():0;
    const CurrentDeviceKv current_kv{layer,position,{device?device->data:nullptr,elements,device?device->memory:DeviceMemory::cuda},deferred};
    try {
        if (source) impl_->transport.bind_current(source,current_kv);
        mask = impl_->device.prepare(work->history, work->selection, reuses_sync(),source?&current_kv:nullptr,
                                     work->archive_at_attention,
                                     impl_->session.budget().infllm_attention ? impl_->session.budget().local : 0,plan,plan?impl_->session.budget().total:0);
        impl_->transport.clear_current();
        if (early_enabled() && !work->archive_at_attention && !reuses_sync()) {
            const auto completed=impl_->trace.now();
            impl_->schedule_->fence({work->frame.block_h2d_ready},completed,"block_uploads_complete");
        }
    } catch (...) { impl_->transport.clear_current(); throw; }
    for (const auto & lease : work->history) host.unpin(lease);
    work->history.clear();
    // 沿用原来的下一层 SSD 启动前沿；缩短 attention 准备不能以晚读下一层为代价。
    if (work->deferred_archive && impl_->mode != ScheduleMode::naive &&
        impl_->session.geometry().layers > 1 && impl_->transport.defer_prefetch_slots())
        impl_->next_layer(work);
    work->consumed = true;
    const auto epoch=impl_->device.attention_epoch();
    if (impl_->events) impl_->events->arm(layer,epoch);
    if (!early_enabled()) {
        const auto completed=impl_->trace.now();
        work->dag.complete(history_h2d, completed, "serial_upload_complete");
        work->dag.complete(current_h2d, completed, "serial_upload_complete");
        ++impl_->totals.history_ready_receipts;
        work->dag.start(attention, completed);
    } else {
        if (reuses_sync()) {
            impl_->transport.wait_on_compute();
            if (work->archive_at_attention) {
                // Figure 11(c)'s second Sync is the shared load/upload frontier.
                // The compute stream waits on the last copy event, so attention
                // can be dispatched without a host wait. Record that boundary
                // here rather than when its later completion receipt arrives.
                const auto now=impl_->trace.now();
                work->dag.complete(history_h2d,now,"attention_upload_dependency");
                work->dag.complete(current_h2d,now,"attention_upload_dependency");
                impl_->schedule_->fence({work->frame.block_h2d_ready},now,"attention_upload_dependency");
                ++impl_->totals.history_ready_receipts;
                work->dag.start(attention,now);
            }
        } else {
            work->dag.complete(current_h2d, impl_->trace.now(), "upload_complete");
            ++impl_->totals.history_ready_receipts;
            work->dag.start(attention, impl_->trace.now());
        }
        // 非 deferred 路径仍在 attention 派发前沿启动下一层预测读；
        // deferred CUDA 路径已在 block_reads_ready 处提前启动。
        if (!work->deferred_archive && impl_->mode != ScheduleMode::naive && impl_->session.geometry().layers > 1 &&
            (work->archive_at_attention || !reuses_sync()))
            impl_->next_layer(work);
        if (deferred && !work->archive_at_attention && !work->archive_from_projection)
            impl_->transport.start_archive(impl_->device.current_slots({layer,position}), position,nullptr,false,layer);
        ++impl_->totals.worker_jobs;
        impl_->worker.submit([this, work,epoch] {
            std::lock_guard<std::mutex> lock(impl_->mutex);
            if (work->archive_at_attention) {
                impl_->progress_after_attention(work,epoch);
                return;
            }
            if (reuses_sync()) {
                impl_->device.wait_history_ready();
                work->dag.complete(current_h2d, impl_->trace.now(), "shared_upload_batch");
                impl_->schedule_->fence({work->frame.block_h2d_ready},impl_->trace.now(),"block_uploads_complete");
                ++impl_->totals.history_ready_receipts;
                work->dag.start(attention, impl_->trace.now());
                if (!work->deferred_archive && impl_->session.geometry().layers > 1) impl_->next_layer(work);
            }
            // Figure 11(c): next-layer SSD reads may run during attention;
            // only next-layer H2D and current Store await its completion proof.
            impl_->progress_after_attention(work,epoch);
        });
    }
    return mask;
}
// 图边界的完成入口；确认 attention 后才复用其占用的显存槽位。
void GgmlPrefetch::completed(std::uint64_t epoch) {
    trace::Scope wait("CPU Wait Attention Release");
    if (impl_->events && epoch!=impl_->device.attention_epoch()) return;
    if (impl_->events) {
        impl_->events->boundary(AttentionProof::attention_boundary,epoch);
        impl_->worker.wait_until([&] { return impl_->released_epoch.load(std::memory_order_acquire)>=epoch; });
        if (impl_->released_epoch.load(std::memory_order_acquire)>=epoch) return;
    }
    impl_->worker.join();
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (impl_->device.attention_pending() && epoch == impl_->device.attention_epoch()) {
        impl_->release_attention("attention_backend_complete",{},early_enabled());
    }
}
void GgmlPrefetch::process_complete() {
    if (impl_->events) impl_->events->boundary(AttentionProof::process_boundary);
    impl_->worker.join();
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (impl_->device.attention_pending()) {
        if (reuses_sync()) {
            impl_->release_attention("process_synchronize_reuse");
        } else {
            impl_->transport.synchronize_compute();
            if (impl_->events) impl_->events->retire_after_sync();
            impl_->release_attention("explicit_fallback");
        }
    }
}
void * GgmlPrefetch::probability_compute_stream() const {
    return impl_->mode == ScheduleMode::sync_reuse ? impl_->transport.cuda_compute_stream() : nullptr;
}
void GgmlPrefetch::quiesce() {
    if (impl_->quiesced) return;
    if (impl_->events) impl_->events->stop();
    std::exception_ptr error;
    try { impl_->worker.join(); } catch (...) { error = std::current_exception(); }
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->transport.synchronize_compute(); impl_->transport.drain();
    if (!error && impl_->device.attention_pending() && impl_->work &&
        (impl_->work->archive_at_attention || impl_->work->archive_from_projection) &&
        impl_->work->dag.snapshot(kv_d2h).state==TaskState::running) {
        try {
            impl_->finish_archive(impl_->work);
            // Quiesce may follow an interrupted graph whose attention was
            // never submitted. Drain the real archive/write without recording
            // the canceled frame as a successfully scheduled attention/store.
            (void) impl_->session.prefetcher().store_full_layer(impl_->work->layer);
        } catch (...) { error=std::current_exception(); }
    }
    impl_->transport.clear_archive();
    if (impl_->events) impl_->events->retire_after_sync();
    try { impl_->device.wait_transfers(); } catch (...) { if (!error) error = std::current_exception(); }
    if (impl_->work) {
        for (const auto & lease : impl_->work->history) {
            try { impl_->session.prefetcher().unpin(lease); } catch (...) { if (!error) error=std::current_exception(); }
        }
        impl_->work->history.clear();
    }
    try {
        if (impl_->device.attention_pending()) (void) impl_->device.attention_complete(impl_->device.attention_epoch());
    } catch (...) { if (!error) error = std::current_exception(); }
    try { impl_->device.finish(); } catch (...) { if (!error) error = std::current_exception(); }
    try {
        impl_->session.prefetcher().finish_stores();
        impl_->observe_stores();
        if (impl_->prediction) impl_->finish_prediction(impl_->prediction->layer,impl_->prediction->position,
            "prediction_canceled_at_quiesce");
    } catch (...) { if (!error) error = std::current_exception(); }
    for (const auto & frame : impl_->storing) {
        try { if (!frame->dag.finished()) frame->dag.abort(impl_->trace.now()); }
        catch (...) { if (!error) error = std::current_exception(); }
    }
    impl_->storing.clear();
    try {
        if (impl_->work && !impl_->work->dag.finished()) impl_->work->dag.abort(impl_->trace.now());
    } catch (...) { if (!error) error=std::current_exception(); }
    try {
        if (impl_->work && impl_->work->blocks && !impl_->work->blocks->finished()) impl_->work->blocks->abort();
    } catch (...) { if (!error) error=std::current_exception(); }
    try { impl_->trace.flush(); } catch (...) { if (!error) error = std::current_exception(); }
    try { impl_->block_trace.flush(); } catch (...) { if (!error) error = std::current_exception(); }
    impl_->quiesced = true;
    if (error) std::rethrow_exception(error);
}
DeviceCacheStats GgmlPrefetch::stats() const { std::lock_guard<std::mutex> lock(impl_->mutex); return impl_->device.stats(); }
ScheduleStats GgmlPrefetch::schedule_stats() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto result = impl_->totals;
    const auto transport = impl_->transport.stats();
    result.coalesce_uploads=transport.coalesce_uploads;
    result.event_waits = transport.event_waits; result.batch_waits = transport.batch_waits;
    result.stream_waits = transport.stream_waits; result.staging_bytes = transport.staging_bytes;
    result.backend_drains = transport.backend_drains; result.backend_compute_waits = transport.backend_compute_waits;
    result.batch_groups = transport.batch_groups; result.events_coalesced = transport.events_coalesced;
    result.copy_event_queries=transport.copy_event_queries;
    result.historical_upload_batches=transport.historical_upload_batches;
    result.historical_upload_blocks=transport.historical_upload_blocks;
    result.historical_upload_ranges=transport.historical_upload_ranges;
    result.archive_attention_reuses=transport.archive_attention_reuses;
    result.archive_separate_completions=transport.archive_separate_completions;
    return result;
}
} // namespace solid

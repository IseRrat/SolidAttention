// 构造 GGML 自定义节点及其 CPU 回调；设备实现由 CUDA/SYCL 后端接入。
#include "solid/device_ops.hpp"
#include <algorithm>
#include "solid/kv_store.hpp"
#include <stdexcept>

namespace solid {
namespace {
void forward(ggml_tensor * output, int ith, int, void *) {
    if (ith) return;
    GGML_ASSERT(device_op_supported(output));
    switch (device_op(output)) {
        case DeviceOp::local_keys: {
            const auto binding = local_keys_binding(output);
            const auto * ring = reinterpret_cast<const Half *>(binding.ring);
            const auto * current = static_cast<const Half *>(output->src[0]->data);
            auto * target = static_cast<Half *>(output->data);
            const auto width = output->ne[0], tokens = output->ne[1], heads = output->ne[2];
            const auto first = static_cast<std::int64_t>(*static_cast<const std::int32_t *>(output->src[1]->data));
            const auto origin = first + output->src[0]->ne[2] - tokens;
            for (std::int64_t h = 0; h < heads; ++h) for (std::int64_t t = 0; t < tokens; ++t) {
                const auto p = origin + t;
                for (std::int64_t d = 0; d < width; ++d) target[(h * tokens + t) * width + d] = p < 0 ? Half{0} :
                    p >= first ? current[((p - first) * heads + h) * 2 * width + d] :
                    ring[(p % binding.capacity * heads + h) * width + d];
            }
            break;
        }
        case DeviceOp::compact_mask: {
            const auto * plan=static_cast<const std::int32_t *>(output->src[0]->data);
            auto * mask=static_cast<Half *>(output->data);
            const auto total=output->ne[0],heads=output->src[0]->ne[1],group=output->ne[2]/heads;
            const auto local=compact_mask_binding(output).local;
            for (std::int64_t q=0;q<output->ne[2];++q) for (std::int64_t i=0;i<total;++i) {
                const auto * row=plan+(q/group)*(total+2);
                const bool valid=i<local ? i>=local-row[total] : i<local+row[total+1];
                mask[q*total+i]=valid?Half{0}:Half{0xfc00};
            }
            break;
        }
        case DeviceOp::staged_indices: {
            const auto total=output->ne[0], heads=output->ne[1];
            const auto slots=ggml_nelements(output->src[0])/heads;
            const auto group=ggml_nelements(output->src[1])/(slots*heads);
            const int local=local_keys_binding(output).capacity;
            const auto * markers=static_cast<const Half *>(output->src[0]->data);
            const auto * mask=static_cast<const Half *>(output->src[1]->data);
            auto * physical=static_cast<std::int32_t *>(output->data);
            auto * logical=physical+total*heads;
            for (std::int64_t h=0;h<heads;++h) {
                auto * p=physical+h*total; auto * l=logical+h*total;
                std::fill_n(p,total,-1); int padding=-1, globals=0;
                for (std::int64_t i=0;i<slots;++i) {
                    if (from_half(mask[h*group*slots+i])!=0.f) { if (padding<0) padding=i; continue; }
                    const auto marker=from_half(markers[h*slots+i]);
                    const auto target=marker>0.f ? static_cast<int>(marker)-1 : marker<0.f ?
                        local+static_cast<int>(-marker-1.f) : local+globals++;
                    GGML_ASSERT(target>=0 && target<total);
                    p[target]=i; l[target]=i;
                }
                for (std::int64_t i=0;i<total;++i) if (p[i]<0) { GGML_ASSERT(padding>=0); p[i]=padding; l[i]=padding; }
            }
            break;
        }
        case DeviceOp::query_token:
        case DeviceOp::kv_token: *static_cast<float *>(output->data) = 0; break;
        case DeviceOp::release_mask:
        case DeviceOp::attention_result:
        case DeviceOp::prefill_result:
            if (output->data!=output->src[0]->data) std::memcpy(output->data, output->src[0]->data, ggml_nbytes(output));
            break;
        case DeviceOp::consolidate_kv: {
            auto * target = static_cast<Half *>(output->data);
            const auto width = output->ne[0]/2;
            for (std::int64_t p=0;p<output->ne[2];++p) for (std::int64_t h = 0; h < output->ne[1]; ++h) for (int plane = 0; plane < 2; ++plane) {
                const auto * source = static_cast<const unsigned char *>(output->src[plane]->data)+p*output->src[plane]->nb[2]+h*output->src[plane]->nb[1];
                for (std::int64_t d = 0; d < width; ++d) {
                    float value; std::memcpy(&value, source+d*sizeof(float), sizeof(value));
                    target[((p*output->ne[1]+h)*2+plane)*width+d] = to_half(value);
                }
            }
            break;
        }
        default: GGML_ABORT("unknown SolidAttention device operation");
    }
}
ggml_tensor * make(ggml_context * context, ggml_type type, const std::int64_t * shape, ggml_tensor ** sources,
                   int count, DeviceOp kind, const char * name) {
    auto * output = kind==DeviceOp::prefill_result || kind==DeviceOp::attention_result?
        ggml_custom_inplace(context,sources[0],sources+1,count-1,forward,1,nullptr):
        ggml_custom_4d(context,type,shape[0],shape[1],shape[2],shape[3],sources,count,forward,1,nullptr);
    const DeviceOpBinding binding{DeviceOpBinding{}.magic,1,kind};
    std::memcpy(reinterpret_cast<unsigned char *>(output->op_params)+device_op_offset,&binding,sizeof(binding));
    if (!device_op_supported(output)) throw std::invalid_argument("unsupported device operation shape or dependencies");
    ggml_set_name(output,name);
    return output;
}
}
ggml_tensor * device_compact_mask(ggml_context * context,ggml_tensor * plan,std::uint32_t query_heads,std::uint32_t local) {
    const std::int64_t shape[]{plan->ne[0]-2,1,query_heads,1};
    auto * result=make(context,GGML_TYPE_F16,shape,&plan,1,DeviceOp::compact_mask,"solid_compact_mask");
    const CompactMaskBinding binding{local,query_heads};
    std::memcpy(reinterpret_cast<unsigned char *>(result->op_params)+48,&binding,sizeof(binding));
    return result;
}

ggml_tensor * device_staged_indices(ggml_context * context, ggml_tensor * markers, ggml_tensor * mask,
                                    std::uint32_t total, std::uint32_t heads, std::uint32_t local) {
    const std::int64_t shape[]{total,heads,2,1};
    ggml_tensor * sources[]{markers,mask};
    auto * result=make(context,GGML_TYPE_I32,shape,sources,2,DeviceOp::staged_indices,"solid_staged_indices");
    const LocalKeysBinding binding{0,local,0};
    std::memcpy(reinterpret_cast<unsigned char *>(result->op_params)+local_keys_offset,&binding,sizeof(binding));
    return result;
}

ggml_tensor * device_query_token(ggml_context * context, ggml_tensor * query, ggml_tensor * dependency) {
    const std::int64_t shape[]{1,1,1,1};
    ggml_tensor * sources[]{query, dependency};
    return make(context,GGML_TYPE_F32,shape,sources,dependency ? 2 : 1,DeviceOp::query_token,"solid_device_query_token");
}
ggml_tensor * device_attention_result(ggml_context * context, ggml_tensor * output, ggml_tensor * receipt, ggml_tensor * kv, ggml_tensor * scores) {
    if (scores && !kv) throw std::invalid_argument("device attention scores require retained KV");
    ggml_tensor * sources[]{output, receipt, kv, scores};
    return make(context, GGML_TYPE_F32, output->ne, sources, scores ? 4 : kv ? 3 : 2, DeviceOp::attention_result, "solid_device_attention_result");
}
ggml_tensor * device_kv_token(ggml_context * context, ggml_tensor * kv) {
    const std::int64_t shape[]{1,1,1,1};
    return make(context,GGML_TYPE_F32,shape,&kv,1,DeviceOp::kv_token,"solid_device_kv_ready");
}
ggml_tensor * device_local_keys(ggml_context * context, ggml_tensor * current_kv, ggml_tensor * positions,
                               const DeviceKeyWindow & window, std::uint32_t tokens) {
    if (!current_kv || !positions || !window.data || !window.capacity || !tokens) throw std::invalid_argument("local key window is missing");
    ggml_tensor * sources[]{current_kv, positions};
    auto * result = ggml_custom_4d(context, GGML_TYPE_F16, current_kv->ne[0] / 2, tokens, current_kv->ne[1], 1,
                                  sources, 2, forward, 1, nullptr);
    const DeviceOpBinding operation{DeviceOpBinding{}.magic, 1, DeviceOp::local_keys};
    const LocalKeysBinding binding{reinterpret_cast<std::uintptr_t>(window.data), window.capacity, 0};
    std::memcpy(reinterpret_cast<unsigned char *>(result->op_params) + device_op_offset, &operation, sizeof(operation));
    std::memcpy(reinterpret_cast<unsigned char *>(result->op_params) + local_keys_offset, &binding, sizeof(binding));
    if (!device_op_supported(result)) throw std::invalid_argument("local key window shape");
    ggml_set_name(result, "infllm_local_keys");
    return result;
}
ggml_tensor * device_consolidate_kv(ggml_context * context, ggml_tensor * key, ggml_tensor * value,
                                   ggml_tensor * query, ggml_tensor * early) {
    const std::int64_t shape[]{2*key->ne[0],key->ne[1],key->ne[2],1};
    ggml_tensor * sources[]{key,value,query,early};
    return make(context,GGML_TYPE_F16,shape,sources,4,DeviceOp::consolidate_kv,"solid_device_kv_fp16");
}
ggml_tensor * device_release_mask(ggml_context * context, ggml_tensor * mask, ggml_tensor * kv, ggml_tensor * query) {
    ggml_tensor * sources[]{mask,kv,query};
    return make(context,mask->type,mask->ne,sources,query?3:2,DeviceOp::release_mask,"solid_device_release_mask");
}
ggml_tensor * device_prefill_result(ggml_context * context,ggml_tensor * output,ggml_tensor * control,ggml_tensor * query,ggml_tensor * kv) {
    ggml_tensor * sources[]{output,control,query,kv};
    return make(context,GGML_TYPE_F32,output->ne,sources,4,DeviceOp::prefill_result,"solid_device_prefill_result");
}
} // namespace solid

// GGML 自定义操作的 CUDA 实现，包括 KV 交织、局部 Key 聚集与 attention 输出依赖。
#pragma once

#include "solid/device_ops.hpp"
#include "solid/local_keys.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace solid {
namespace device_ops_detail {
// 每个 query 头按紧凑计划生成逻辑 mask；不扫描整个 KV 槽位空间。
static __global__ void compact_mask(const int * plan,std::uint16_t * output,int total,int group,int local,int count) {
    for (int i=blockIdx.x*blockDim.x+threadIdx.x;i<count;i+=gridDim.x*blockDim.x) {
        const int rank=i%total,head=(i/total)/group;
        const int * row=plan+head*(total+2);
        const bool valid=rank<local ? rank>=local-row[total] : rank<local+row[total+1];
        output[i]=valid?0:0xfc00;
    }
}
// 每个 KV 头独立构造物理/逻辑行号；保留历史 rank 和近期窗口顺序。
static __global__ void staged_indices(const __half * markers,const __half * mask,int * output,
                                     int slots,int total,int heads,int group,int local) {
    const int h=blockIdx.x;
    int * p=output+h*total; int * l=output+total*heads+h*total;
    __shared__ int padding;
    if (!threadIdx.x) padding=slots;
    for (int i=threadIdx.x;i<total;i+=blockDim.x) p[i]=-1;
    __syncthreads();
    for (int i=threadIdx.x;i<slots;i+=blockDim.x) {
        if (__half2float(mask[h*group*slots+i])!=0.f) { atomicMin(&padding,i); continue; }
        const float marker=__half2float(markers[h*slots+i]);
        int target;
        if (marker>0.f) target=static_cast<int>(marker)-1;
        else if (marker<0.f) target=local+static_cast<int>(-marker-1.f);
        else {
            // 零 marker 仅用于未编号历史；按原 CPU 顺序计算 rank。
            int rank=0;
            for (int j=0;j<i;++j) if (__half2float(mask[h*group*slots+j])==0.f &&
                __half2float(markers[h*slots+j])==0.f) ++rank;
            target=local+rank;
        }
        p[target]=i; l[target]=i;
    }
    __syncthreads();
    for (int i=threadIdx.x;i<total;i+=blockDim.x) if (p[i]<0) { p[i]=padding; l[i]=padding; }
}
static __global__ void query_token(float * output) { *output = 0; }
static __global__ void consolidate(const char * key, const char * value, __half * output,
                                    std::size_t key_stride, std::size_t value_stride,std::size_t key_token_stride,std::size_t value_token_stride,
                                    std::uint64_t width, std::uint64_t heads,std::uint64_t tokens) {
    for (auto i = static_cast<std::uint64_t>(blockIdx.x)*blockDim.x+threadIdx.x;
         i < tokens*heads*2*width; i += static_cast<std::uint64_t>(gridDim.x)*blockDim.x) {
        const auto token=i/(heads*2*width),head=(i/(2*width))%heads,d=i%width;
        const auto * row = (i/width)%2 ? value+token*value_token_stride+head*value_stride : key+token*key_token_stride+head*key_stride;
        output[i] = __float2half_rn(reinterpret_cast<const float *>(row)[d]);
    }
}
static __global__ void copy_result(const std::uint32_t * source,std::uint32_t * output,std::uint64_t count) {
    for (auto i=static_cast<std::uint64_t>(blockIdx.x)*blockDim.x+threadIdx.x;i<count;
         i+=static_cast<std::uint64_t>(gridDim.x)*blockDim.x) output[i]=source[i];
}
static __global__ void copy_mask(const std::uint16_t * source, std::uint16_t * output, std::uint64_t count) {
    for (auto i = static_cast<std::uint64_t>(blockIdx.x)*blockDim.x+threadIdx.x;
         i < count; i += static_cast<std::uint64_t>(gridDim.x)*blockDim.x) output[i] = source[i];
}
}
inline cudaError_t cuda_device_op(ggml_tensor * output, cudaStream_t stream) {
    if (!device_op_supported(output)) return cudaErrorInvalidValue;
    const auto count = static_cast<std::uint64_t>(ggml_nelements(output));
    const auto grid = static_cast<unsigned>((count+255)/256 > 65535 ? 65535 : (count+255)/256);
    switch (device_op(output)) {
        case DeviceOp::compact_mask:
            device_ops_detail::compact_mask<<<grid,256,0,stream>>>(static_cast<const int *>(output->src[0]->data),
                static_cast<std::uint16_t *>(output->data),output->ne[0],output->ne[2]/output->src[0]->ne[1],
                compact_mask_binding(output).local,count); break;
        case DeviceOp::staged_indices: {
            const auto heads=output->ne[1],slots=ggml_nelements(output->src[0])/heads;
            device_ops_detail::staged_indices<<<heads,256,0,stream>>>(
                static_cast<const __half *>(output->src[0]->data),static_cast<const __half *>(output->src[1]->data),
                static_cast<int *>(output->data),slots,output->ne[0],heads,
                ggml_nelements(output->src[1])/(slots*heads),local_keys_binding(output).capacity);
            break;
        }
        case DeviceOp::local_keys: {
            const auto binding = local_keys_binding(output);
            device_ops_detail::gather_local_keys<<<grid,256,0,stream>>>(reinterpret_cast<const std::uint16_t *>(binding.ring),
                static_cast<const std::uint16_t *>(output->src[0]->data), static_cast<std::uint16_t *>(output->data),
                static_cast<const std::int32_t *>(output->src[1]->data), 0, output->src[0]->ne[2], output->ne[1],
                binding.capacity, output->ne[2], output->ne[0]);
            break;
        }
        case DeviceOp::query_token:
        case DeviceOp::kv_token:

            device_ops_detail::query_token<<<1,1,0,stream>>>(static_cast<float *>(output->data));
            break;
        case DeviceOp::consolidate_kv:
            device_ops_detail::consolidate<<<grid,256,0,stream>>>(static_cast<const char *>(output->src[0]->data),
                static_cast<const char *>(output->src[1]->data),static_cast<__half *>(output->data),output->src[0]->nb[1],
                output->src[1]->nb[1],output->src[0]->nb[2],output->src[1]->nb[2],output->ne[0]/2,output->ne[1],output->ne[2]); break;
        case DeviceOp::release_mask:
            device_ops_detail::copy_mask<<<grid,256,0,stream>>>(static_cast<const std::uint16_t *>(output->src[0]->data),
                static_cast<std::uint16_t *>(output->data),count*ggml_type_size(output->type)/sizeof(std::uint16_t)); break;
        case DeviceOp::prefill_result:
        case DeviceOp::attention_result:
            if (output->data==output->src[0]->data) return cudaSuccess;
            device_ops_detail::copy_result<<<grid,256,0,stream>>>(static_cast<const std::uint32_t *>(output->src[0]->data),
                static_cast<std::uint32_t *>(output->data),count); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
} // namespace solid

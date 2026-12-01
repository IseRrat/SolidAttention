// 核对 GPU/CPU 索引生成：物理槽位乱序、历史 rank、近期顺序与无效补位。
#pragma once
#include "solid/device_ops.hpp"
#include "solid/kv_store.hpp"
#include "ggml-backend.h"
#include <memory>
#include <vector>
#include <stdexcept>
inline void check_staged_indices(ggml_backend_t backend) {
    std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx(ggml_init({1024*1024,nullptr,true}),ggml_free);
    constexpr int slots=8,heads=2,group=3,total=6,local=2;
    auto * markers=ggml_new_tensor_1d(ctx.get(),GGML_TYPE_F16,slots*heads);
    auto * mask=ggml_new_tensor_1d(ctx.get(),GGML_TYPE_F16,slots*heads*group);
    auto * ids=solid::device_staged_indices(ctx.get(),markers,mask,total,heads,local);
    auto * graph=ggml_new_graph_custom(ctx.get(),32,false);ggml_build_forward_expand(graph,ids);
    std::unique_ptr<ggml_backend_buffer,decltype(&ggml_backend_buffer_free)> buf(ggml_backend_alloc_ctx_tensors(ctx.get(),backend),ggml_backend_buffer_free);
    for (int epoch=0;epoch<8;++epoch) {
        std::vector<solid::Half> m(slots*heads),valid(slots*heads*group,solid::Half{0xfc00});
        std::vector<int> expected(total*heads*2),actual(expected.size());
        for (int h=0;h<heads;++h) {
            const auto slot=[&](int i){return (i+epoch+h)%slots;};
            const int rows[]{4,1,3,0};const float rank[]{1,2,-1,-2};
            for (int k=0;k<4;++k) { int r=slot(rows[k]);m[h*slots+r]=solid::to_half(rank[k]);
                for (int q=0;q<group;++q) valid[(h*group+q)*slots+r]=0; }
            int padding=0;while (valid[h*group*slots+padding]==0) ++padding;
            for(int i=0;i<total;++i) for(int plane=0;plane<2;++plane)
                expected[plane*total*heads+h*total+i]=i<4?slot(rows[i]):padding;
        }
        ggml_backend_tensor_set(markers,m.data(),0,m.size()*sizeof(solid::Half));
        ggml_backend_tensor_set(mask,valid.data(),0,valid.size()*sizeof(solid::Half));
        if(ggml_backend_graph_compute(backend,graph)!=GGML_STATUS_SUCCESS) throw std::runtime_error("staged indices compute");
        ggml_backend_tensor_get(ids,actual.data(),0,actual.size()*sizeof(int));
        if(actual!=expected) throw std::runtime_error("staged indices order/padding mismatch");
    }
}

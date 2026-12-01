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
// 两种 GQA 头拥有不同的有效近期/历史数量，验证紧凑计划和 I32 依赖复制。
inline void check_compact_plan(ggml_backend_t backend) {
    std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx(ggml_init({1024*1024,nullptr,true}),ggml_free);
    constexpr int total=11,local=4,heads=2,group=3;
    auto * plan=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_I32,total+2,heads);
    auto * k=ggml_new_tensor_3d(ctx.get(),GGML_TYPE_F32,1,heads,1);
    auto * q=ggml_new_tensor_3d(ctx.get(),GGML_TYPE_F32,1,heads*group,1);
    auto * token=solid::device_query_token(ctx.get(),q);
    auto * kv=solid::device_consolidate_kv(ctx.get(),k,k,q,token);
    auto * copied=solid::device_release_mask(ctx.get(),plan,kv,q);
    auto * mask=solid::device_compact_mask(ctx.get(),copied,heads*group,local);
    auto * graph=ggml_new_graph_custom(ctx.get(),32,false);ggml_build_forward_expand(graph,mask);
    std::unique_ptr<ggml_backend_buffer,decltype(&ggml_backend_buffer_free)> buf(ggml_backend_alloc_ctx_tensors(ctx.get(),backend),ggml_backend_buffer_free);
    std::vector<float> zero(heads*group,0);
    ggml_backend_tensor_set(k,zero.data(),0,ggml_nbytes(k));
    ggml_backend_tensor_set(q,zero.data(),0,ggml_nbytes(q));
    for (int epoch=0;epoch<8;++epoch) {
        std::vector<std::int32_t> input((total+2)*heads),copy(input.size());
        std::vector<solid::Half> actual(total*heads*group),expected(actual.size(),solid::Half{0xfc00});
        for (int h=0;h<heads;++h) {
            const int recent=(epoch+h)%(local+1),history=(epoch*3+h)%(total-local+1);
            auto * row=input.data()+h*(total+2);
            for(int i=0;i<total;++i) row[i]=0x12340000+epoch*100+h*total+i;
            row[total]=recent;row[total+1]=history;
            for(int g=0;g<group;++g) {
                auto * valid=expected.data()+(h*group+g)*total;
                for(int i=local-recent;i<local+history;++i) valid[i]=0;
            }
        }
        ggml_backend_tensor_set(plan,input.data(),0,ggml_nbytes(plan));
        if(ggml_backend_graph_compute(backend,graph)!=GGML_STATUS_SUCCESS) throw std::runtime_error("compact row plan compute");
        ggml_backend_tensor_get(copied,copy.data(),0,ggml_nbytes(copied));
        ggml_backend_tensor_get(mask,actual.data(),0,ggml_nbytes(mask));
        if(copy!=input || actual!=expected) throw std::runtime_error("compact row plan mask or I32 copy mismatch");
    }
}

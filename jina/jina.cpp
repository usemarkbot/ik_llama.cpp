#include "llama.h"
#include <algorithm>
#include <cstdio>
#include <vector>
#include <cmath>

static llama_model * model;
static llama_context * ctx;
static constexpr int limit=4096, dim=2816;
extern "C" int jina_open(const char * path, int threads) {
    if (model || threads<1) return -1;
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    mp.use_mmap=true;
    model=llama_model_load_from_file(path,mp);
    if(!model || llama_model_n_embd(model)!=dim || llama_n_vocab(model)!=262411) return -2;
    auto cp=llama_context_default_params();
    cp.n_ctx=limit;
    cp.n_batch=512;
    cp.n_ubatch=256;
    cp.n_threads=cp.n_threads_batch=threads;
    cp.embeddings=true;
    cp.pooling_type=LLAMA_POOLING_TYPE_NONE;
    cp.flash_attn=true;
    ctx=llama_init_from_model(model,cp);
    return ctx?0:-3;
}
// Caller serializes access. Export final normalized hidden state before Gemma LM head.
extern "C" int jina_hidden(llama_token * tokens,int n,float * dst){
    if (!ctx || n<1 || n>limit) return -1;
    for(int i=0;i<n;++i) if(tokens[i]<0 || tokens[i]>=262411) return -2;
    // Cache one complete batch of the static Jina system prompt. Never
    // retain user state across requests, even for an identical input.
    static std::vector<llama_token> cached;
    const bool reusable=n>256 && cached.size()==256 &&
        std::equal(cached.begin(),cached.end(),tokens) &&
        llama_kv_cache_seq_pos_min(ctx,0)==0 &&
        llama_kv_cache_seq_pos_max(ctx,0)>=255 &&
        llama_kv_cache_seq_rm(ctx,0,256,-1);
    cached.clear();
    if(!reusable) llama_kv_cache_clear(ctx);
    for(int start=reusable?256:0;start<n;start+=256){
        int count=std::min(n-start,256);
        auto batch=llama_batch_get_one(tokens+start,count,start,0);
        std::vector<int8_t> outputs(count,0);
        outputs.back()=1;
        batch.logits=outputs.data();
        if(llama_decode(ctx,batch)!=0) return -3;
    }
    const float * row=llama_get_embeddings_ith(ctx,-1);
    if (!row) return -4;
    for(int i=0;i<dim;++i){
        if(!std::isfinite(row[i]))return -5;
        dst[i]=row[i];
    }
    if(n>256 && llama_kv_cache_seq_rm(ctx,0,256,-1)) cached.assign(tokens,tokens+256);
    else llama_kv_cache_clear(ctx);
    return 0;
}

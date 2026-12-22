// Exact radix Top-K. Preserve finite handling, ascending IDs above the threshold,
// and most recent first on ties. The compact path never assumes a distribution.
// If the winning coarse bucket is too full, the original dense scans are used.
template<int V,int H,int LIMIT,bool MATCH,bool SHRINK,int PAD>
__device__ __forceinline__ void q14_select(
    const float* __restrict__ scores_in, const int32_t* __restrict__ positions, int32_t* __restrict__ topk_out,
    int row_offset, int row_cnt, int max_seq, int topk){
    const int r_local=blockIdx.x;
    if(r_local>=row_cnt)return;
    const int r=row_offset+r_local;
    const int pos=positions[r];
    if(pos<topk)return;
    const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
    const float* scores=scores_in+(int64_t)r_local*max_seq;
    int32_t* out=topk_out+(int64_t)r*topk;
    static_assert(H>=11&&H<=12,"histogram bits");
    constexpr int bins_max=(1<<H)>2048?(1<<H):2048;
    constexpr int L=LIMIT>0?LIMIT:1;
    constexpr unsigned FULL=0xffffffffu;
    __shared__ uint32_t hist[bins_max+PAD*32];
    __shared__ uint32_t keys[L];
    __shared__ int32_t ids[L];
    __shared__ uint32_t wc[16],wo[16],total,cut,keep,coarse;
    uint32_t prefix=0,mask=0,rem=uint32_t(topk);
    int end=pos;
    bool compact=false;
    const uint32_t lower=(1u<<lane)-1;
    // A block handles one row. The rank within a span is ascending or
    // descending, determined by the order in which the caller assigns lanes.
    auto scanBlock=[&](uint32_t packed){
        if(!lane)wc[warp]=packed;
        __syncthreads();
        if(!warp){
            const uint32_t n=lane<16?wc[lane]:0u;
            uint32_t p=n;
#pragma unroll
            for(int step=1;step<16;step*=2){
                const uint32_t a=__shfl_up_sync(FULL,p,step);
                if(lane>=step)p+=a;
            }
            if(lane<16)wo[lane]=p-n;
            if(lane==15)total=p;
        }
        __syncthreads();
    };
    auto add=[&](uint32_t key,int shift,uint32_t m){
        uint32_t bucket=(key>>shift)&m;
        if constexpr(MATCH){
            const uint32_t am=__activemask();
            const uint32_t eq=__match_any_sync(am,bucket);
            if(lane==__ffs(eq)-1)atomicAdd(hist+bucket,__popc(eq));
        }else atomicAdd(hist+bucket,1u);
    };
#pragma unroll 1
    for(int pass=0;pass<3;++pass){
        const int stop=pass==0?32-H:pass==1?10:0;
        const int start=pass==0?32:pass==1?32-H:10;
        const uint32_t bins=1u<<(start-stop), digit=bins-1;
        for(uint32_t b=tid;b<bins;b+=512)hist[b]=0;
        __syncthreads();
        if(compact){
            for(int j=tid;j<=end;j+=512){
                uint32_t key=keys[j];
                if((key&mask)==prefix)add(key,stop,digit);
            }
        }else{
            const int n4=(reinterpret_cast<uintptr_t>(scores)&15u)?0:(pos+1)/4;
            const float4* src=reinterpret_cast<const float4*>(scores);
            for(int j=tid;j<n4;j+=512){
                const float4 a=__ldg(src+j);
                const uint32_t k[4]={ml5_f32_to_ordered_u32(a.x),ml5_f32_to_ordered_u32(a.y),ml5_f32_to_ordered_u32(a.z),ml5_f32_to_ordered_u32(a.w)};
#pragma unroll
                for(int l=0;l<4;l++)if((k[l]&mask)==prefix)add(k[l],stop,digit);
            }
            for(int j=4*n4+tid;j<=pos;j+=512){
                const uint32_t key=ml5_f32_to_ordered_u32(__ldg(scores+j));
                if((key&mask)==prefix)add(key,stop,digit);
            }
        }
        __syncthreads();
        const uint32_t per=bins/512,last=bins-1-tid*per;
        uint32_t count=0;
        for(uint32_t b=0;b<per;b++)count+=hist[last-b];
        uint32_t scan=count;
#pragma unroll
        for(int step=1;step<32;step*=2){
            const uint32_t prev=__shfl_up_sync(FULL,scan,step);
            if(lane>=step)scan+=prev;
        }
        if(lane==31)wc[warp]=scan;
        __syncthreads();
        uint32_t before=scan-count;
        for(int j=0;j<warp;j++)before+=wc[j];
        if(before<rem&&before+count>=rem){
            for(uint32_t b=0;b<per;b++){
                uint32_t v=hist[last-b];
                if(before+v>=rem){
                    cut=prefix|((last-b)<<stop);
                    keep=rem-before;
                    coarse=before+v;
                    break;
                }
                before+=v;
            }
        }
        __syncthreads();
        prefix=cut;rem=keep;mask|=digit<<stop;
        const int reservoir=coarse;
        __syncthreads();
        // Keep all possible output keys in their original order. Do not lose
        // their exact low bits, including the sign of zero.
        if constexpr(LIMIT){
            if(!pass&&reservoir<=LIMIT&&pos>=8192){
                constexpr int span=512*V;
                int emitted=0;
                for(int start=0;start<=pos;start+=span){
                    uint32_t key[V],at[V],packed=0;
                    const int first=start+warp*32*V+lane;
#pragma unroll
                    for(int i=0;i<V;i++){
                        const int j=first+i*32;
                        key[i]=j<=pos?ml5_f32_to_ordered_u32(__ldg(scores+j)):0;
                        bool hit=j<=pos&&key[i]>=prefix;
                        const uint32_t votes=__ballot_sync(FULL,hit);
                        at[i]=hit?packed+__popc(votes&lower):0xffffffffu;
                        packed+=__popc(votes);
                    }
                    scanBlock(packed);
                    const int base=emitted+int(wo[warp]);
#pragma unroll
                    for(int i=0;i<V;i++)if(at[i]!=0xffffffffu){
                        int idx=base+int(at[i]);
                        keys[idx]=key[i];ids[idx]=first+i*32;
                    }
                    emitted+=int(total);
                    __syncthreads();
                    if(emitted==reservoir)break;
                }
                compact=true;end=reservoir-1;
            }
        }
    }
    const uint32_t thresh=prefix,gt_count=uint32_t(topk)-rem;
    uint32_t left=gt_count,filled=0;
    constexpr int W=SHRINK?2:V,span=512*W;
    for(int start=(end/span)*span;start>=0;start-=span){
        const int first=start+span-1-warp*32*W-lane;
        uint32_t masks[W],packed=0;
#pragma unroll
        for(int i=0;i<W;i++){
            int t=first-i*32;
            uint32_t key=t<=end?(compact?keys[t]:ml5_f32_to_ordered_u32(__ldg(scores+t))):0u;
            bool gt=t<=end&&key>thresh;
            bool eq=t<=end&&key==thresh&&filled<rem;
            uint32_t bg=__ballot_sync(FULL,gt);
            uint32_t be=__ballot_sync(FULL,eq);
            masks[i]=gt?0x80000000u|((packed&65535u)+__popc(bg&lower)):eq?0x40000000u|((packed>>16)+__popc(be&lower)):0u;
            packed+=__popc(bg)+(__popc(be)<<16);
        }
        scanBlock(packed);
        const uint32_t before=wo[warp],cnt=total;
#pragma unroll
        for(int i=0;i<W;i++)if(masks[i]){
            const int t=first-i*32;
            uint32_t at=masks[i]&65535u;
            int id=compact?ids[t]:t;
            if(masks[i]>>31)out[left-1-(before&65535u)-at]=id;
            else{
                uint32_t tie=filled+(before>>16)+at;
                if(tie<rem)out[gt_count+tie]=id;
            }
        }
        left-=cnt&65535u;filled+=cnt>>16;
        __syncthreads();
        if(!left&&filled>=rem)break;
    }
}

extern "C" __global__ void __launch_bounds__(512) tf_ml5_dsa_topk_select(const float* scores_in,
    const int32_t* positions,int32_t* topk_out,int row_offset,int row_cnt,int max_seq,int topk){
    q14_select<4,12,3584,false,true,0>(scores_in,positions,topk_out,row_offset,row_cnt,max_seq,topk);
}

// Exact radix Top-K. Preserve finite handling, ascending IDs above the threshold,
// and most recent first on ties. The compact path never assumes a distribution.
// If the winning coarse bucket is too full, the original dense scans are used.
template<int V,int H,int LIMIT,bool MATCH,bool SHRINK,int PAD>
__device__ __forceinline__ void q29_select(
    const float* __restrict__ scores_in, const int32_t* __restrict__ positions, int32_t* __restrict__ topk_out,
    int row_offset, int row_cnt, int max_seq, int topk){
    const int r_local=blockIdx.x;
    if(r_local>=row_cnt)return;
    const int r=row_offset+r_local;
    // The sibling physically follows the proposals but its logical prefix
    // contains only the root. Keep the logical order for ties. Never expose
    // any ID between the root and its sibling to the sibling's attention.
    const int physical=positions[r];
    const bool sibling=row_offset==0 && row_cnt>=3 && r_local==row_cnt-1;
    const int pos=sibling?positions[0]+1:physical;
    const auto physicalKey=[&](int j){return (sibling&&j==pos)?physical:j;};
    if(pos<topk)return;
    const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
    const float* scores=scores_in+(int64_t)r_local*max_seq;
    int32_t* out=topk_out+(int64_t)r*topk;
    static_assert(H>=11&&H<=12,"histogram bits");
    constexpr int bins_max=(1<<H)>2048?(1<<H):2048;
    constexpr int L=LIMIT>0?LIMIT:1;
    constexpr unsigned FULL=0xffffffffu;
    __shared__ uint32_t hist[bins_max+PAD*32];
    __shared__ uint32_t keys[L];
    __shared__ int32_t ids[L];
    __shared__ uint32_t wc[16],wo[16],total,cut,keep,coarse;
    uint32_t prefix=0,mask=0,rem=uint32_t(topk);
    int end=pos;
    bool compact=false;
    const uint32_t lower=(1u<<lane)-1;
    // A block handles one row. The rank within a span is ascending or
    // descending, determined by the order in which the caller assigns lanes.
    auto scanBlock=[&](uint32_t packed){
        if(!lane)wc[warp]=packed;
        __syncthreads();
        if(!warp){
            const uint32_t n=lane<16?wc[lane]:0u;
            uint32_t p=n;
#pragma unroll
            for(int step=1;step<16;step*=2){
                const uint32_t a=__shfl_up_sync(FULL,p,step);
                if(lane>=step)p+=a;
            }
            if(lane<16)wo[lane]=p-n;
            if(lane==15)total=p;
        }
        __syncthreads();
    };
    auto add=[&](uint32_t key,int shift,uint32_t m){
        uint32_t bucket=(key>>shift)&m;
        if constexpr(MATCH){
            const uint32_t am=__activemask();
            const uint32_t eq=__match_any_sync(am,bucket);
            if(lane==__ffs(eq)-1)atomicAdd(hist+bucket,__popc(eq));
        }else atomicAdd(hist+bucket,1u);
    };
#pragma unroll 1
    for(int pass=0;pass<3;++pass){
        const int stop=pass==0?32-H:pass==1?10:0;
        const int start=pass==0?32:pass==1?32-H:10;
        const uint32_t bins=1u<<(start-stop), digit=bins-1;
        for(uint32_t b=tid;b<bins;b+=512)hist[b]=0;
        __syncthreads();
        if(compact){
            for(int j=tid;j<=end;j+=512){
                uint32_t key=keys[j];
                if((key&mask)==prefix)add(key,stop,digit);
            }
        }else{
            const int n4=(reinterpret_cast<uintptr_t>(scores)&15u)?0:(pos+1-int(sibling))/4;
            const float4* src=reinterpret_cast<const float4*>(scores);
            for(int j=tid;j<n4;j+=512){
                const float4 a=__ldg(src+j);
                const uint32_t k[4]={ml5_f32_to_ordered_u32(a.x),ml5_f32_to_ordered_u32(a.y),ml5_f32_to_ordered_u32(a.z),ml5_f32_to_ordered_u32(a.w)};
#pragma unroll
                for(int l=0;l<4;l++)if((k[l]&mask)==prefix)add(k[l],stop,digit);
            }
            for(int j=4*n4+tid;j<=pos;j+=512){
                const uint32_t key=ml5_f32_to_ordered_u32(__ldg(scores+physicalKey(j)));
                if((key&mask)==prefix)add(key,stop,digit);
            }
        }
        __syncthreads();
        const uint32_t per=bins/512,last=bins-1-tid*per;
        uint32_t count=0;
        for(uint32_t b=0;b<per;b++)count+=hist[last-b];
        uint32_t scan=count;
#pragma unroll
        for(int step=1;step<32;step*=2){
            const uint32_t prev=__shfl_up_sync(FULL,scan,step);
            if(lane>=step)scan+=prev;
        }
        if(lane==31)wc[warp]=scan;
        __syncthreads();
        uint32_t before=scan-count;
        for(int j=0;j<warp;j++)before+=wc[j];
        if(before<rem&&before+count>=rem){
            for(uint32_t b=0;b<per;b++){
                uint32_t v=hist[last-b];
                if(before+v>=rem){
                    cut=prefix|((last-b)<<stop);
                    keep=rem-before;
                    coarse=before+v;
                    break;
                }
                before+=v;
            }
        }
        __syncthreads();
        prefix=cut;rem=keep;mask|=digit<<stop;
        const int reservoir=coarse;
        __syncthreads();
        // Keep all possible output keys in their original order. Do not lose
        // their exact low bits, including the sign of zero.
        if constexpr(LIMIT){
            if(!pass&&reservoir<=LIMIT&&pos>=8192){
                constexpr int span=512*V;
                int emitted=0;
                for(int start=0;start<=pos;start+=span){
                    uint32_t key[V],at[V],packed=0;
                    const int first=start+warp*32*V+lane;
#pragma unroll
                    for(int i=0;i<V;i++){
                        const int j=first+i*32;
                        key[i]=j<=pos?ml5_f32_to_ordered_u32(__ldg(scores+physicalKey(j))):0;
                        bool hit=j<=pos&&key[i]>=prefix;
                        const uint32_t votes=__ballot_sync(FULL,hit);
                        at[i]=hit?packed+__popc(votes&lower):0xffffffffu;
                        packed+=__popc(votes);
                    }
                    scanBlock(packed);
                    const int base=emitted+int(wo[warp]);
#pragma unroll
                    for(int i=0;i<V;i++)if(at[i]!=0xffffffffu){
                        int idx=base+int(at[i]);
                        keys[idx]=key[i];ids[idx]=first+i*32;
                    }
                    emitted+=int(total);
                    __syncthreads();
                    if(emitted==reservoir)break;
                }
                compact=true;end=reservoir-1;
            }
        }
    }
    const uint32_t thresh=prefix,gt_count=uint32_t(topk)-rem;
    uint32_t left=gt_count,filled=0;
    constexpr int W=SHRINK?2:V,span=512*W;
    for(int start=(end/span)*span;start>=0;start-=span){
        const int first=start+span-1-warp*32*W-lane;
        uint32_t masks[W],packed=0;
#pragma unroll
        for(int i=0;i<W;i++){
            int t=first-i*32;
            uint32_t key=t<=end?(compact?keys[t]:ml5_f32_to_ordered_u32(__ldg(scores+physicalKey(t)))):0u;
            bool gt=t<=end&&key>thresh;
            bool eq=t<=end&&key==thresh&&filled<rem;
            uint32_t bg=__ballot_sync(FULL,gt);
            uint32_t be=__ballot_sync(FULL,eq);
            masks[i]=gt?0x80000000u|((packed&65535u)+__popc(bg&lower)):eq?0x40000000u|((packed>>16)+__popc(be&lower)):0u;
            packed+=__popc(bg)+(__popc(be)<<16);
        }
        scanBlock(packed);
        const uint32_t before=wo[warp],cnt=total;
#pragma unroll
        for(int i=0;i<W;i++)if(masks[i]){
            const int t=first-i*32;
            uint32_t rank_item=masks[i]&65535u;
            int id=physicalKey(compact?ids[t]:t);
            if(masks[i]>>31)out[left-1-(before&65535u)-rank_item]=id;
            else{
                uint32_t tie=filled+(before>>16)+rank_item;
                if(tie<rem)out[gt_count+tie]=id;
            }
        }
        left-=cnt&65535u;filled+=cnt>>16;
        __syncthreads();
        if(!left&&filled>=rem)break;
    }
}

extern "C" __global__ void __launch_bounds__(512) tf_ml5_dsa_topk_branch(const float* scores_in,
    const int32_t* positions,int32_t* topk_out,int row_offset,int row_cnt,int max_seq,int topk){
    q29_select<4,12,3584,false,true,0>(scores_in,positions,topk_out,row_offset,row_cnt,max_seq,topk);
}

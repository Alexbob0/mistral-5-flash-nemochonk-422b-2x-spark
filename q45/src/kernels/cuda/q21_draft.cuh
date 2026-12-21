// Multiple simultaneous draft heads share the packed weight reads.
// Identical 32-wide K partitions, FP16 FMA order, FP32 reductions and token-ID tie breaks.
template<int ROWS,int NT,int LAYOUT,int CACHE>
__device__ __forceinline__ void q19_head(
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_scales,
    const int32_t* __restrict__ token_ids, const __nv_bfloat16* __restrict__ X,
    float* __restrict__ part_vals, int32_t* __restrict__ part_ids,
    int B, int N, int K, int num_parts){
    constexpr int NB=176,NW=NT/32;
    const int part=blockIdx.x,b=blockIdx.y*ROWS;
    if(K!=5632 || b>=B || part>=num_parts)return;
    const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
    __shared__ uint4 sx[ROWS][NB*4];
    __shared__ float vals[ROWS][NW];
    __shared__ int32_t ids[ROWS][NW];
    auto offset=[](int blk,int g){
        if constexpr(LAYOUT==1)return g*NB+blk;
        if constexpr(LAYOUT==2)return blk*4+(g^((blk>>1)&3));
        return blk*4+g;
    };
    for(int j=tid;j<ROWS*4*NB;j+=NT){
        int r=j/(4*NB),k=j%(4*NB);
        int row=min(b+r,B-1);
        uint4 xb=__ldg(reinterpret_cast<const uint4*>(X)+row*(4*NB)+k);
        half2 tmp[4];
        const __nv_bfloat162* p=reinterpret_cast<const __nv_bfloat162*>(&xb);
#pragma unroll
        for(int g=0;g<4;++g){
            const float2 a=__bfloat1622float2(p[g]);
            tmp[g]=__floats2half2_rn(a.x,a.y);
        }
        sx[r][offset(k>>2,k&3)]=*reinterpret_cast<const uint4*>(tmp);
    }
    __syncthreads();
    const int len=(N+num_parts-1)/num_parts,begin=part*len,end=min(N,begin+len);
    float best[ROWS];
    int32_t id[ROWS];
#pragma unroll
    for(int r=0;r<ROWS;++r){best[r]=-1e30f;id[r]=0x7fffffff;}
    for(int row=begin+warp;row<end;row+=NW){
        float acc[ROWS]={};
        const uint4* codes=reinterpret_cast<const uint4*>(w_codes)+row*NB;
        const uint8_t* scales=w_scales+row*NB;
#pragma unroll 1
        for(int blk=lane;blk<NB;blk+=32){
            uint4 p=CACHE?__ldg(codes+blk):ml5_turbo::ld_noalloc_v4(codes+blk);
            float sc=e8m0_to_f32(CACHE?__ldg(scales+blk):ml5_turbo::ld_noalloc_u8(scales+blk));
            const uint8_t* bytes=reinterpret_cast<const uint8_t*>(&p);
            half2 d0[ROWS],d1[ROWS];
#pragma unroll
            for(int r=0;r<ROWS;++r){d0[r]=d1[r]=__float2half2_rn(0.f);}
#pragma unroll
            for(int g=0;g<4;++g){
                half2 w[4];
#pragma unroll
                for(int q=0;q<4;++q)w[q]=ml5_turbo::cvt_e2m1x2_f16x2(bytes[g*4+q]);
#pragma unroll
                for(int r=0;r<ROWS;++r){
                    const uint4 vec=sx[r][offset(blk,g)];
                    const half2* x=reinterpret_cast<const half2*>(&vec);
                    d0[r]=__hfma2(w[0],x[0],d0[r]);
                    d1[r]=__hfma2(w[1],x[1],d1[r]);
                    d0[r]=__hfma2(w[2],x[2],d0[r]);
                    d1[r]=__hfma2(w[3],x[3],d1[r]);
                }
            }
#pragma unroll
            for(int r=0;r<ROWS;++r){
                float2 f=__half22float2(__hadd2(d0[r],d1[r]));
                acc[r]=fmaf(f.x+f.y,sc,acc[r]);
            }
        }
        const int32_t gid=__ldg(token_ids+row);
#pragma unroll
        for(int r=0;r<ROWS;++r){
            float a=warp_reduce_sum(acc[r]);
            if(lane==0&&(a>best[r]||(a==best[r]&&gid<id[r]))){best[r]=a;id[r]=gid;}
        }
    }
    if(lane==0){
#pragma unroll
        for(int r=0;r<ROWS;++r){vals[r][warp]=best[r];ids[r][warp]=id[r];}
    }
    __syncthreads();
    if(tid<ROWS&&b+tid<B){
        float v=vals[tid][0];int32_t k=ids[tid][0];
#pragma unroll
        for(int t=1;t<NW;++t){
            float q=vals[tid][t];int32_t y=ids[tid][t];
            if(q>v||(q==v&&y<k)){v=q;k=y;}
        }
        part_vals[(b+tid)*num_parts+part]=v;
        part_ids[(b+tid)*num_parts+part]=k;
    }
}

// Multiple simultaneous draft heads share the packed weight reads.
// Identical 32-wide K partitions, FP16 FMA order, FP32 reductions and token-ID tie breaks.
template<int ROWS,int NT,int LAYOUT,int CACHE>
__device__ __forceinline__ void q21_logits(
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ out,
    int B, int N, int K, int num_parts){
    constexpr int NB=176,NW=NT/32;
    const int part=blockIdx.x,b=blockIdx.y*ROWS;
    if(K!=5632 || b>=B || part>=num_parts)return;
    const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
    __shared__ uint4 sx[ROWS][NB*4];
    auto offset=[](int blk,int g){
        if constexpr(LAYOUT==1)return g*NB+blk;
        if constexpr(LAYOUT==2)return blk*4+(g^((blk>>1)&3));
        return blk*4+g;
    };
    for(int j=tid;j<ROWS*4*NB;j+=NT){
        int r=j/(4*NB),k=j%(4*NB);
        int row=min(b+r,B-1);
        uint4 xb=__ldg(reinterpret_cast<const uint4*>(X)+row*(4*NB)+k);
        half2 tmp[4];
        const __nv_bfloat162* p=reinterpret_cast<const __nv_bfloat162*>(&xb);
#pragma unroll
        for(int g=0;g<4;++g){
            const float2 a=__bfloat1622float2(p[g]);
            tmp[g]=__floats2half2_rn(a.x,a.y);
        }
        sx[r][offset(k>>2,k&3)]=*reinterpret_cast<const uint4*>(tmp);
    }
    __syncthreads();
    const int len=(N+num_parts-1)/num_parts,begin=part*len,end=min(N,begin+len);
    for(int row=begin+warp;row<end;row+=NW){
        float acc[ROWS]={};
        const uint4* codes=reinterpret_cast<const uint4*>(w_codes)+row*NB;
        const uint8_t* scales=w_scales+row*NB;
#pragma unroll 1
        for(int blk=lane;blk<NB;blk+=32){
            uint4 p=CACHE?__ldg(codes+blk):ml5_turbo::ld_noalloc_v4(codes+blk);
            float sc=e8m0_to_f32(CACHE?__ldg(scales+blk):ml5_turbo::ld_noalloc_u8(scales+blk));
            const uint8_t* bytes=reinterpret_cast<const uint8_t*>(&p);
            half2 d0[ROWS],d1[ROWS];
#pragma unroll
            for(int r=0;r<ROWS;++r){d0[r]=d1[r]=__float2half2_rn(0.f);}
#pragma unroll
            for(int g=0;g<4;++g){
                half2 w[4];
#pragma unroll
                for(int q=0;q<4;++q)w[q]=ml5_turbo::cvt_e2m1x2_f16x2(bytes[g*4+q]);
#pragma unroll
                for(int r=0;r<ROWS;++r){
                    const uint4 vec=sx[r][offset(blk,g)];
                    const half2* x=reinterpret_cast<const half2*>(&vec);
                    d0[r]=__hfma2(w[0],x[0],d0[r]);
                    d1[r]=__hfma2(w[1],x[1],d1[r]);
                    d0[r]=__hfma2(w[2],x[2],d0[r]);
                    d1[r]=__hfma2(w[3],x[3],d1[r]);
                }
            }
#pragma unroll
            for(int r=0;r<ROWS;++r){
                float2 f=__half22float2(__hadd2(d0[r],d1[r]));
                acc[r]=fmaf(f.x+f.y,sc,acc[r]);
            }
        }

#pragma unroll
        for(int r=0;r<ROWS;++r){
            float a=warp_reduce_sum(acc[r]);
            if(lane==0&&b+r<B)out[(b+r)*N+row]=__float2bfloat16(a);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) q21_g2(
    const uint8_t* w, const uint8_t* s,const int32_t* ids,const __nv_bfloat16* x,
    float* pv,int32_t* pi,int B,int N,int K,int num_parts){
    q19_head<2,256,1,0>(w,s,ids,x,pv,pi,B,N,K,num_parts);
}
extern "C" __global__ void __launch_bounds__(256) q21_s2(
    const uint8_t* w,const uint8_t* s,const __nv_bfloat16* x,__nv_bfloat16* out,
    int B,int N,int K,int num_parts){
    q21_logits<2,256,1,0>(w,s,x,out,B,N,K,num_parts);
}
extern "C" __global__ void __launch_bounds__(256) q21_g3(
    const uint8_t* w, const uint8_t* s,const int32_t* ids,const __nv_bfloat16* x,
    float* pv,int32_t* pi,int B,int N,int K,int num_parts){
    q19_head<3,256,1,0>(w,s,ids,x,pv,pi,B,N,K,num_parts);
}
extern "C" __global__ void __launch_bounds__(256) q21_s3(
    const uint8_t* w,const uint8_t* s,const __nv_bfloat16* x,__nv_bfloat16* out,
    int B,int N,int K,int num_parts){
    q21_logits<3,256,1,0>(w,s,x,out,B,N,K,num_parts);
}
extern "C" __global__ void __launch_bounds__(512) q21_g4(
    const uint8_t* w, const uint8_t* s,const int32_t* ids,const __nv_bfloat16* x,
    float* pv,int32_t* pi,int B,int N,int K,int num_parts){
    q19_head<4,512,1,0>(w,s,ids,x,pv,pi,B,N,K,num_parts);
}
extern "C" __global__ void __launch_bounds__(512) q21_s4(
    const uint8_t* w,const uint8_t* s,const __nv_bfloat16* x,__nv_bfloat16* out,
    int B,int N,int K,int num_parts){
    q21_logits<4,512,1,0>(w,s,x,out,B,N,K,num_parts);
}

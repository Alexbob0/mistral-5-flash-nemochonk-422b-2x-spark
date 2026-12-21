// K=5632. A warp works on one or two output columns. The lane order
// stays identical to tf_ml5_bf16_gemm_batch, including the final FP32 sum.
template<int COL, int ROW, int U, typename T>
__device__ __forceinline__ void q9_dot(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ X,
    T* __restrict__ Y, int B, int N) {
    constexpr int K=5632,L=K/8;
    const int lane=threadIdx.x&31;
    const int n=(blockIdx.x*(blockDim.x>>5)+(threadIdx.x>>5))*COL;
    const int b=ROW*blockIdx.y;
    if(n>=N||b>=B)return;
    const uint4* wp=reinterpret_cast<const uint4*>(W)+n*L+lane;
    const uint4* xp=reinterpret_cast<const uint4*>(X)+b*L+lane;
    static_assert(COL==2 || COL==1);
    float acc[COL][ROW]={};
#pragma unroll U
    for(int k=0;k<L;k+=32){
        uint4 w[COL],x[ROW];
#pragma unroll
        for(int i=0;i<COL;++i)w[i]=__ldg(wp+i*L+k);
#pragma unroll
        for(int r=0;r<ROW;++r)x[r]=__ldg(xp+min(B-b-1,r)*L+k);
#pragma unroll
        for(int j=0;j<4;++j){
            float2 w2[COL],x2[ROW];
#pragma unroll
            for(int i=0;i<COL;++i)w2[i]=__bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(w+i)[j]);
#pragma unroll
            for(int r=0;r<ROW;++r)x2[r]=__bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(x+r)[j]);
            if constexpr(COL==2) {
#pragma unroll
                for(int r=0;r<ROW;++r){
                    float2 a={acc[0][r],acc[1][r]};
                    a=__ffma2_rn(make_float2(w2[0].x,w2[1].x),make_float2(x2[r].x,x2[r].x),a);
                    a=__ffma2_rn(make_float2(w2[0].y,w2[1].y),make_float2(x2[r].y,x2[r].y),a);
                    acc[0][r]=a.x;acc[1][r]=a.y;
                }
            } else if constexpr(ROW>=2){
#pragma unroll
                for(int r=0;r<ROW;r+=2) {
                    float2 a={acc[0][r],acc[0][r+1]};
                    a=__ffma2_rn(make_float2(x2[r].x,x2[r+1].x),make_float2(w2[0].x,w2[0].x),a);
                    a=__ffma2_rn(make_float2(x2[r].y,x2[r+1].y),make_float2(w2[0].y,w2[0].y),a);
                    acc[0][r]=a.x;acc[0][r+1]=a.y;
                }
            } else {
                acc[0][0]=fmaf(w2[0].x,x2[0].x,acc[0][0]);
                acc[0][0]=fmaf(w2[0].y,x2[0].y,acc[0][0]);
            }
        }
    }
#pragma unroll
    for (int i=0;i<COL;++i){
#pragma unroll
        for(int r=0;r<ROW;++r){
            float s=warp_reduce_sum(acc[i][r]);
            if(lane==0&&b+r<B) {
                if constexpr(sizeof(T)==4)Y[(b+r)*N+n+i]=s;
                else Y[(b+r)*N+n+i]=__float2bfloat16(s);
            }
        }
    }
}

extern "C" __global__ void q9_c1r1u6b(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Y, int B, int N, int K) {
    q9_dot<1,1,6>(W,X,Y,B,N);
}


extern "C" __global__ void q9_c1r1u6f(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ X,
    float* __restrict__ Y, int B, int N, int K) {
    q9_dot<1,1,6>(W,X,Y,B,N);
}


extern "C" __global__ void q9_c1r4u6b(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Y, int B, int N, int K) {
    q9_dot<1,4,6>(W,X,Y,B,N);
}


extern "C" __global__ void q9_c1r4u6f(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ X,
    float* __restrict__ Y, int B, int N, int K) {
    q9_dot<1,4,6>(W,X,Y,B,N);
}

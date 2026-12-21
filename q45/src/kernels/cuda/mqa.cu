#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
// Direct implementation with the reference dot-product and online softmax
// reduction order. Several warps score independent keys of one head.
template<int T, int R, int U, bool STAGE>
__device__ __forceinline__ void q9_mqa_body(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ k_pool, const float* __restrict__ ks_pool,
    const uint8_t* __restrict__ v_pool, const float* __restrict__ vs_pool,
    const int32_t* __restrict__ indices, __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slots, const int32_t* __restrict__ pos,
    int B, int max_seq, int heads, int dim, int topk, float scale, int sibling) {
  const int b=blockIdx.y,h=blockIdx.x,tid=threadIdx.x,warp=tid>>5,lane=tid&31;
  if (b>=B || h>=heads || dim!=256) return;
  const int first=(b*heads+h)*256,p=pos[b];
  const bool indexed=indices && p>=topk;
  const bool fork=sibling && !indexed && b==B-1 && B>=3;
  const int count=fork ? pos[0]+2 : min(p+1,topk);
  const int start=max(p+1-topk,0);
  const int64_t base=int64_t(slots[b])*max_seq;
  constexpr int W=T/32,D=256/T;
  static_assert(D==1 || D==2 || D==4);
  __shared__ float score[R],vs[R];
  __shared__ __align__(16) uint8_t val[STAGE?R:1][256];
  float q[8],o[D]={},m=-1e30f,l=0.f;
#pragma unroll
  for(int j=0;j<8;j++) q[j]=__bfloat162float(Q[first+lane*8+j]);
  for (int tile=0;tile<count;tile+=R) {
    const int n=min(R,count-tile);
#pragma unroll 4
    for(int u=warp;u<n;u+=W) {
      const int i=tile+u;
      const int r=indexed ? indices[int64_t(b)*topk+i] : (fork && i==count-1 ? p : start+i);
      const int64_t row=base+r;
      const uint2 rk=*reinterpret_cast<const uint2*>(k_pool+row*256+lane*8);
      const float ks=ks_pool[row];
      if constexpr(STAGE) {
        const uint2 rv=*reinterpret_cast<const uint2*>(v_pool+row*256+lane*8);
        *reinterpret_cast<uint2*>(&val[u][lane*8])=rv;
        if(lane==0) vs[u]=vs_pool[row];
      }
      float dot=0.f;
#pragma unroll
      for(int j=0;j<4;j++) {
        const uint16_t ka=(j<2?rk.x:rk.y)>>((j%2)*16);
        const float2 ak=__half22float2(__nv_cvt_fp8x2_to_halfraw2(ka,__NV_E4M3));
        dot=fmaf(q[2*j],ak.x*ks,dot);
        dot=fmaf(q[2*j+1],ak.y*ks,dot);
      }
#pragma unroll
      for(int d=16;d>0;d>>=1) dot+=__shfl_xor_sync(0xffffffffu,dot,d);
      if (lane==0) score[u]=dot*scale;
    }
    __syncthreads();
#pragma unroll U
    for(int u=0;u<n;u++){
      const int i=tile+u;
      const int r=STAGE?0:(indexed ? indices[int64_t(b)*topk+i] : (fork && i==count-1 ? p : start+i));
      const int64_t row=base+r;
      const float sc=score[u],nm=fmaxf(m,sc);
      const float a=expf(m-nm),prob=expf(sc-nm);
      const uint8_t *ptr=STAGE?val[u]:v_pool+row*256;
      const float vsc=STAGE?vs[u]:vs_pool[row];
      if constexpr(D==1) {
        const float v=__half2float(__nv_cvt_fp8_to_halfraw(ptr[tid],__NV_E4M3))*vsc;
        o[0]=fmaf(prob,v,o[0]*a);
      } else {
#pragma unroll
        for(int j=0;j<D/2;j++){
          const uint16_t hv=*reinterpret_cast<const uint16_t*>(ptr+tid*D+2*j);
          const float2 av=__half22float2(__nv_cvt_fp8x2_to_halfraw2(hv,__NV_E4M3));
          o[2*j]=fmaf(prob,av.x*vsc,o[2*j]*a);
          o[2*j+1]=fmaf(prob,av.y*vsc,o[2*j+1]*a);
        }
      }
      l=l*a+prob;
      m=nm;
    }
    __syncthreads();
  }
  const float inv=l>0.f?1.f/l:0.f;
#pragma unroll
  for(int j=0;j<D;j++) out[first+tid*D+j]=__float2bfloat16(o[j]*inv);
}
extern "C" __global__ __launch_bounds__(32) void q9_u6(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ k_pool, const float* __restrict__ ks_pool,
    const uint8_t* __restrict__ v_pool, const float* __restrict__ vs_pool,
    const int32_t* __restrict__ indices, __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slots, const int32_t* __restrict__ pos,
    int B, int max_seq, int heads, int dim, int topk, float scale, int sibling) {
  const int b=blockIdx.y, h=blockIdx.x, lane=threadIdx.x;
  if (b>=B || h>=heads || dim!=256) return;
  const int first=(b*heads+h)*256+lane*8;
  const int p=pos[b];
  const bool indexed=indices && p>=topk;
  const bool fork=sibling && !indexed && b==B-1 && B>=3;
  const int count=fork ? pos[0]+2 : min(p+1,topk);
  const int start=max(p+1-topk,0);
  const int64_t base=int64_t(slots[b])*max_seq;
  float q[8],o[8]={},m=-1e30f,l=0.f;
#pragma unroll
  for(int j=0;j<8;j++) q[j]=__bfloat162float(Q[first+j]);
#pragma unroll 6
  for(int i=0;i<count;i++){
    const int r=indexed ? indices[int64_t(b)*topk+i] : (fork && i==count-1 ? p : start+i);
    const int64_t row=base+r;
    const uint2 rk=*reinterpret_cast<const uint2*>(k_pool+row*256+lane*8);
    const uint2 rv=*reinterpret_cast<const uint2*>(v_pool+row*256+lane*8);
    const float ks=ks_pool[row],vs=vs_pool[row];
    float dot=0.f;
    float2 values[4];
#pragma unroll
    for(int j=0;j<4;j++) {
      const uint16_t ka=(j<2?rk.x:rk.y)>>((j%2)*16);
      const uint16_t va=(j<2?rv.x:rv.y)>>((j%2)*16);
      const float2 ak=__half22float2(__nv_cvt_fp8x2_to_halfraw2(ka,__NV_E4M3));
      const float2 av=__half22float2(__nv_cvt_fp8x2_to_halfraw2(va,__NV_E4M3));
      dot=fmaf(q[2*j],ak.x*ks,dot);
      dot=fmaf(q[2*j+1],ak.y*ks,dot);
      values[j]=__fmul2_rn(av,make_float2(vs,vs));
    }
#pragma unroll
    for(int d=16;d>0;d>>=1) dot+=__shfl_xor_sync(0xffffffffu,dot,d);
    const float score=dot*scale,nm=fmaxf(m,score);
    const float a=expf(m-nm),prob=expf(score-nm);
#pragma unroll
    for(int j=0;j<4;j++) {
      o[2*j]=fmaf(prob,values[j].x,o[2*j]*a);
      o[2*j+1]=fmaf(prob,values[j].y,o[2*j+1]*a);
    }
    l=l*a+prob;
    m=nm;
  }
  const float inv=l>0.f?1.f/l:0.f;
#pragma unroll
  for(int j=0;j<8;j++) out[first+j]=__float2bfloat16(o[j]*inv);
}

extern "C" __global__ __launch_bounds__(32) void q9_u8(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ k_pool, const float* __restrict__ ks_pool,
    const uint8_t* __restrict__ v_pool, const float* __restrict__ vs_pool,
    const int32_t* __restrict__ indices, __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slots, const int32_t* __restrict__ pos,
    int B, int max_seq, int heads, int dim, int topk, float scale, int sibling) {
  const int b=blockIdx.y, h=blockIdx.x, lane=threadIdx.x;
  if (b>=B || h>=heads || dim!=256) return;
  const int first=(b*heads+h)*256+lane*8;
  const int p=pos[b];
  const bool indexed=indices && p>=topk;
  const bool fork=sibling && !indexed && b==B-1 && B>=3;
  const int count=fork ? pos[0]+2 : min(p+1,topk);
  const int start=max(p+1-topk,0);
  const int64_t base=int64_t(slots[b])*max_seq;
  float q[8],o[8]={},m=-1e30f,l=0.f;
#pragma unroll
  for(int j=0;j<8;j++) q[j]=__bfloat162float(Q[first+j]);
#pragma unroll 8
  for(int i=0;i<count;i++){
    const int r=indexed ? indices[int64_t(b)*topk+i] : (fork && i==count-1 ? p : start+i);
    const int64_t row=base+r;
    const uint2 rk=*reinterpret_cast<const uint2*>(k_pool+row*256+lane*8);
    const uint2 rv=*reinterpret_cast<const uint2*>(v_pool+row*256+lane*8);
    const float ks=ks_pool[row],vs=vs_pool[row];
    float dot=0.f;
    float2 values[4];
#pragma unroll
    for(int j=0;j<4;j++) {
      const uint16_t ka=(j<2?rk.x:rk.y)>>((j%2)*16);
      const uint16_t va=(j<2?rv.x:rv.y)>>((j%2)*16);
      const float2 ak=__half22float2(__nv_cvt_fp8x2_to_halfraw2(ka,__NV_E4M3));
      const float2 av=__half22float2(__nv_cvt_fp8x2_to_halfraw2(va,__NV_E4M3));
      dot=fmaf(q[2*j],ak.x*ks,dot);
      dot=fmaf(q[2*j+1],ak.y*ks,dot);
      values[j]=__fmul2_rn(av,make_float2(vs,vs));
    }
#pragma unroll
    for(int d=16;d>0;d>>=1) dot+=__shfl_xor_sync(0xffffffffu,dot,d);
    const float score=dot*scale,nm=fmaxf(m,score);
    const float a=expf(m-nm),prob=expf(score-nm);
#pragma unroll
    for(int j=0;j<4;j++) {
      o[2*j]=fmaf(prob,values[j].x,o[2*j]*a);
      o[2*j+1]=fmaf(prob,values[j].y,o[2*j+1]*a);
    }
    l=l*a+prob;
    m=nm;
  }
  const float inv=l>0.f?1.f/l:0.f;
#pragma unroll
  for(int j=0;j<8;j++) out[first+j]=__float2bfloat16(o[j]*inv);
}

extern "C" __global__ __launch_bounds__(32) void q9_u12(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ k_pool, const float* __restrict__ ks_pool,
    const uint8_t* __restrict__ v_pool, const float* __restrict__ vs_pool,
    const int32_t* __restrict__ indices, __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slots, const int32_t* __restrict__ pos,
    int B, int max_seq, int heads, int dim, int topk, float scale, int sibling) {
  const int b=blockIdx.y, h=blockIdx.x, lane=threadIdx.x;
  if (b>=B || h>=heads || dim!=256) return;
  const int first=(b*heads+h)*256+lane*8;
  const int p=pos[b];
  const bool indexed=indices && p>=topk;
  const bool fork=sibling && !indexed && b==B-1 && B>=3;
  const int count=fork ? pos[0]+2 : min(p+1,topk);
  const int start=max(p+1-topk,0);
  const int64_t base=int64_t(slots[b])*max_seq;
  float q[8],o[8]={},m=-1e30f,l=0.f;
#pragma unroll
  for(int j=0;j<8;j++) q[j]=__bfloat162float(Q[first+j]);
#pragma unroll 12
  for(int i=0;i<count;i++){
    const int r=indexed ? indices[int64_t(b)*topk+i] : (fork && i==count-1 ? p : start+i);
    const int64_t row=base+r;
    const uint2 rk=*reinterpret_cast<const uint2*>(k_pool+row*256+lane*8);
    const uint2 rv=*reinterpret_cast<const uint2*>(v_pool+row*256+lane*8);
    const float ks=ks_pool[row],vs=vs_pool[row];
    float dot=0.f;
    float2 values[4];
#pragma unroll
    for(int j=0;j<4;j++) {
      const uint16_t ka=(j<2?rk.x:rk.y)>>((j%2)*16);
      const uint16_t va=(j<2?rv.x:rv.y)>>((j%2)*16);
      const float2 ak=__half22float2(__nv_cvt_fp8x2_to_halfraw2(ka,__NV_E4M3));
      const float2 av=__half22float2(__nv_cvt_fp8x2_to_halfraw2(va,__NV_E4M3));
      dot=fmaf(q[2*j],ak.x*ks,dot);
      dot=fmaf(q[2*j+1],ak.y*ks,dot);
      values[j]=__fmul2_rn(av,make_float2(vs,vs));
    }
#pragma unroll
    for(int d=16;d>0;d>>=1) dot+=__shfl_xor_sync(0xffffffffu,dot,d);
    const float score=dot*scale,nm=fmaxf(m,score);
    const float a=expf(m-nm),prob=expf(score-nm);
#pragma unroll
    for(int j=0;j<4;j++) {
      o[2*j]=fmaf(prob,values[j].x,o[2*j]*a);
      o[2*j+1]=fmaf(prob,values[j].y,o[2*j+1]*a);
    }
    l=l*a+prob;
    m=nm;
  }
  const float inv=l>0.f?1.f/l:0.f;
#pragma unroll
  for(int j=0;j<8;j++) out[first+j]=__float2bfloat16(o[j]*inv);
}

extern "C" __global__ __launch_bounds__(32) void q9_u16(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ k_pool, const float* __restrict__ ks_pool,
    const uint8_t* __restrict__ v_pool, const float* __restrict__ vs_pool,
    const int32_t* __restrict__ indices, __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slots, const int32_t* __restrict__ pos,
    int B, int max_seq, int heads, int dim, int topk, float scale, int sibling) {
  const int b=blockIdx.y, h=blockIdx.x, lane=threadIdx.x;
  if (b>=B || h>=heads || dim!=256) return;
  const int first=(b*heads+h)*256+lane*8;
  const int p=pos[b];
  const bool indexed=indices && p>=topk;
  const bool fork=sibling && !indexed && b==B-1 && B>=3;
  const int count=fork ? pos[0]+2 : min(p+1,topk);
  const int start=max(p+1-topk,0);
  const int64_t base=int64_t(slots[b])*max_seq;
  float q[8],o[8]={},m=-1e30f,l=0.f;
#pragma unroll
  for(int j=0;j<8;j++) q[j]=__bfloat162float(Q[first+j]);
#pragma unroll 16
  for(int i=0;i<count;i++){
    const int r=indexed ? indices[int64_t(b)*topk+i] : (fork && i==count-1 ? p : start+i);
    const int64_t row=base+r;
    const uint2 rk=*reinterpret_cast<const uint2*>(k_pool+row*256+lane*8);
    const uint2 rv=*reinterpret_cast<const uint2*>(v_pool+row*256+lane*8);
    const float ks=ks_pool[row],vs=vs_pool[row];
    float dot=0.f;
    float2 values[4];
#pragma unroll
    for(int j=0;j<4;j++) {
      const uint16_t ka=(j<2?rk.x:rk.y)>>((j%2)*16);
      const uint16_t va=(j<2?rv.x:rv.y)>>((j%2)*16);
      const float2 ak=__half22float2(__nv_cvt_fp8x2_to_halfraw2(ka,__NV_E4M3));
      const float2 av=__half22float2(__nv_cvt_fp8x2_to_halfraw2(va,__NV_E4M3));
      dot=fmaf(q[2*j],ak.x*ks,dot);
      dot=fmaf(q[2*j+1],ak.y*ks,dot);
      values[j]=__fmul2_rn(av,make_float2(vs,vs));
    }
#pragma unroll
    for(int d=16;d>0;d>>=1) dot+=__shfl_xor_sync(0xffffffffu,dot,d);
    const float score=dot*scale,nm=fmaxf(m,score);
    const float a=expf(m-nm),prob=expf(score-nm);
#pragma unroll
    for(int j=0;j<4;j++) {
      o[2*j]=fmaf(prob,values[j].x,o[2*j]*a);
      o[2*j+1]=fmaf(prob,values[j].y,o[2*j+1]*a);
    }
    l=l*a+prob;
    m=nm;
  }
  const float inv=l>0.f?1.f/l:0.f;
#pragma unroll
  for(int j=0;j<8;j++) out[first+j]=__float2bfloat16(o[j]*inv);
}

extern "C" __global__ __launch_bounds__(32) void q9_u24(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ k_pool, const float* __restrict__ ks_pool,
    const uint8_t* __restrict__ v_pool, const float* __restrict__ vs_pool,
    const int32_t* __restrict__ indices, __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slots, const int32_t* __restrict__ pos,
    int B, int max_seq, int heads, int dim, int topk, float scale, int sibling) {
  const int b=blockIdx.y, h=blockIdx.x, lane=threadIdx.x;
  if (b>=B || h>=heads || dim!=256) return;
  const int first=(b*heads+h)*256+lane*8;
  const int p=pos[b];
  const bool indexed=indices && p>=topk;
  const bool fork=sibling && !indexed && b==B-1 && B>=3;
  const int count=fork ? pos[0]+2 : min(p+1,topk);
  const int start=max(p+1-topk,0);
  const int64_t base=int64_t(slots[b])*max_seq;
  float q[8],o[8]={},m=-1e30f,l=0.f;
#pragma unroll
  for(int j=0;j<8;j++) q[j]=__bfloat162float(Q[first+j]);
#pragma unroll 24
  for(int i=0;i<count;i++){
    const int r=indexed ? indices[int64_t(b)*topk+i] : (fork && i==count-1 ? p : start+i);
    const int64_t row=base+r;
    const uint2 rk=*reinterpret_cast<const uint2*>(k_pool+row*256+lane*8);
    const uint2 rv=*reinterpret_cast<const uint2*>(v_pool+row*256+lane*8);
    const float ks=ks_pool[row],vs=vs_pool[row];
    float dot=0.f;
    float2 values[4];
#pragma unroll
    for(int j=0;j<4;j++) {
      const uint16_t ka=(j<2?rk.x:rk.y)>>((j%2)*16);
      const uint16_t va=(j<2?rv.x:rv.y)>>((j%2)*16);
      const float2 ak=__half22float2(__nv_cvt_fp8x2_to_halfraw2(ka,__NV_E4M3));
      const float2 av=__half22float2(__nv_cvt_fp8x2_to_halfraw2(va,__NV_E4M3));
      dot=fmaf(q[2*j],ak.x*ks,dot);
      dot=fmaf(q[2*j+1],ak.y*ks,dot);
      values[j]=__fmul2_rn(av,make_float2(vs,vs));
    }
#pragma unroll
    for(int d=16;d>0;d>>=1) dot+=__shfl_xor_sync(0xffffffffu,dot,d);
    const float score=dot*scale,nm=fmaxf(m,score);
    const float a=expf(m-nm),prob=expf(score-nm);
#pragma unroll
    for(int j=0;j<4;j++) {
      o[2*j]=fmaf(prob,values[j].x,o[2*j]*a);
      o[2*j+1]=fmaf(prob,values[j].y,o[2*j+1]*a);
    }
    l=l*a+prob;
    m=nm;
  }
  const float inv=l>0.f?1.f/l:0.f;
#pragma unroll
  for(int j=0;j<8;j++) out[first+j]=__float2bfloat16(o[j]*inv);
}

extern "C" __global__ __launch_bounds__(64) void q9_t64r32(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ k_pool, const float* __restrict__ ks_pool,
    const uint8_t* __restrict__ v_pool, const float* __restrict__ vs_pool,
    const int32_t* __restrict__ indices, __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slots, const int32_t* __restrict__ pos,
    int B, int max_seq, int heads, int dim, int topk, float scale, int sibling) {
    q9_mqa_body<64,32,8,1>(Q,k_pool,ks_pool,v_pool,vs_pool,indices,out,slots,pos,B,max_seq,heads,dim,topk,scale,sibling);
}

extern "C" __global__ __launch_bounds__(64) void q9_t64r64(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ k_pool, const float* __restrict__ ks_pool,
    const uint8_t* __restrict__ v_pool, const float* __restrict__ vs_pool,
    const int32_t* __restrict__ indices, __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slots, const int32_t* __restrict__ pos,
    int B, int max_seq, int heads, int dim, int topk, float scale, int sibling) {
    q9_mqa_body<64,64,8,1>(Q,k_pool,ks_pool,v_pool,vs_pool,indices,out,slots,pos,B,max_seq,heads,dim,topk,scale,sibling);
}

extern "C" __global__ __launch_bounds__(64) void q9_t64r128(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ k_pool, const float* __restrict__ ks_pool,
    const uint8_t* __restrict__ v_pool, const float* __restrict__ vs_pool,
    const int32_t* __restrict__ indices, __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slots, const int32_t* __restrict__ pos,
    int B, int max_seq, int heads, int dim, int topk, float scale, int sibling) {
    q9_mqa_body<64,128,8,1>(Q,k_pool,ks_pool,v_pool,vs_pool,indices,out,slots,pos,B,max_seq,heads,dim,topk,scale,sibling);
}

extern "C" __global__ __launch_bounds__(64) void q9_t64r256(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ k_pool, const float* __restrict__ ks_pool,
    const uint8_t* __restrict__ v_pool, const float* __restrict__ vs_pool,
    const int32_t* __restrict__ indices, __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slots, const int32_t* __restrict__ pos,
    int B, int max_seq, int heads, int dim, int topk, float scale, int sibling) {
    q9_mqa_body<64,256,8,0>(Q,k_pool,ks_pool,v_pool,vs_pool,indices,out,slots,pos,B,max_seq,heads,dim,topk,scale,sibling);
}

extern "C" __global__ __launch_bounds__(64) void q9_t64r2048(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ k_pool, const float* __restrict__ ks_pool,
    const uint8_t* __restrict__ v_pool, const float* __restrict__ vs_pool,
    const int32_t* __restrict__ indices, __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slots, const int32_t* __restrict__ pos,
    int B, int max_seq, int heads, int dim, int topk, float scale, int sibling) {
    q9_mqa_body<64,2048,8,0>(Q,k_pool,ks_pool,v_pool,vs_pool,indices,out,slots,pos,B,max_seq,heads,dim,topk,scale,sibling);
}

extern "C" __global__ __launch_bounds__(128) void q9_t128r32(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ k_pool, const float* __restrict__ ks_pool,
    const uint8_t* __restrict__ v_pool, const float* __restrict__ vs_pool,
    const int32_t* __restrict__ indices, __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slots, const int32_t* __restrict__ pos,
    int B, int max_seq, int heads, int dim, int topk, float scale, int sibling) {
    q9_mqa_body<128,32,8,1>(Q,k_pool,ks_pool,v_pool,vs_pool,indices,out,slots,pos,B,max_seq,heads,dim,topk,scale,sibling);
}

extern "C" __global__ __launch_bounds__(128) void q9_t128r64(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ k_pool, const float* __restrict__ ks_pool,
    const uint8_t* __restrict__ v_pool, const float* __restrict__ vs_pool,
    const int32_t* __restrict__ indices, __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slots, const int32_t* __restrict__ pos,
    int B, int max_seq, int heads, int dim, int topk, float scale, int sibling) {
    q9_mqa_body<128,64,8,1>(Q,k_pool,ks_pool,v_pool,vs_pool,indices,out,slots,pos,B,max_seq,heads,dim,topk,scale,sibling);
}

extern "C" __global__ __launch_bounds__(128) void q9_t128r128(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ k_pool, const float* __restrict__ ks_pool,
    const uint8_t* __restrict__ v_pool, const float* __restrict__ vs_pool,
    const int32_t* __restrict__ indices, __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slots, const int32_t* __restrict__ pos,
    int B, int max_seq, int heads, int dim, int topk, float scale, int sibling) {
    q9_mqa_body<128,128,8,1>(Q,k_pool,ks_pool,v_pool,vs_pool,indices,out,slots,pos,B,max_seq,heads,dim,topk,scale,sibling);
}

extern "C" __global__ __launch_bounds__(128) void q9_t128r256(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ k_pool, const float* __restrict__ ks_pool,
    const uint8_t* __restrict__ v_pool, const float* __restrict__ vs_pool,
    const int32_t* __restrict__ indices, __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slots, const int32_t* __restrict__ pos,
    int B, int max_seq, int heads, int dim, int topk, float scale, int sibling) {
    q9_mqa_body<128,256,8,0>(Q,k_pool,ks_pool,v_pool,vs_pool,indices,out,slots,pos,B,max_seq,heads,dim,topk,scale,sibling);
}

extern "C" __global__ __launch_bounds__(128) void q9_t128r2048(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ k_pool, const float* __restrict__ ks_pool,
    const uint8_t* __restrict__ v_pool, const float* __restrict__ vs_pool,
    const int32_t* __restrict__ indices, __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slots, const int32_t* __restrict__ pos,
    int B, int max_seq, int heads, int dim, int topk, float scale, int sibling) {
    q9_mqa_body<128,2048,8,0>(Q,k_pool,ks_pool,v_pool,vs_pool,indices,out,slots,pos,B,max_seq,heads,dim,topk,scale,sibling);
}

extern "C" __global__ __launch_bounds__(256) void q9_t256r32(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ k_pool, const float* __restrict__ ks_pool,
    const uint8_t* __restrict__ v_pool, const float* __restrict__ vs_pool,
    const int32_t* __restrict__ indices, __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slots, const int32_t* __restrict__ pos,
    int B, int max_seq, int heads, int dim, int topk, float scale, int sibling) {
    q9_mqa_body<256,32,8,1>(Q,k_pool,ks_pool,v_pool,vs_pool,indices,out,slots,pos,B,max_seq,heads,dim,topk,scale,sibling);
}

extern "C" __global__ __launch_bounds__(256) void q9_t256r64(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ k_pool, const float* __restrict__ ks_pool,
    const uint8_t* __restrict__ v_pool, const float* __restrict__ vs_pool,
    const int32_t* __restrict__ indices, __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slots, const int32_t* __restrict__ pos,
    int B, int max_seq, int heads, int dim, int topk, float scale, int sibling) {
    q9_mqa_body<256,64,8,1>(Q,k_pool,ks_pool,v_pool,vs_pool,indices,out,slots,pos,B,max_seq,heads,dim,topk,scale,sibling);
}

extern "C" __global__ __launch_bounds__(256) void q9_t256r128(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ k_pool, const float* __restrict__ ks_pool,
    const uint8_t* __restrict__ v_pool, const float* __restrict__ vs_pool,
    const int32_t* __restrict__ indices, __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slots, const int32_t* __restrict__ pos,
    int B, int max_seq, int heads, int dim, int topk, float scale, int sibling) {
    q9_mqa_body<256,128,8,1>(Q,k_pool,ks_pool,v_pool,vs_pool,indices,out,slots,pos,B,max_seq,heads,dim,topk,scale,sibling);
}

extern "C" __global__ __launch_bounds__(256) void q9_t256r256(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ k_pool, const float* __restrict__ ks_pool,
    const uint8_t* __restrict__ v_pool, const float* __restrict__ vs_pool,
    const int32_t* __restrict__ indices, __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slots, const int32_t* __restrict__ pos,
    int B, int max_seq, int heads, int dim, int topk, float scale, int sibling) {
    q9_mqa_body<256,256,8,0>(Q,k_pool,ks_pool,v_pool,vs_pool,indices,out,slots,pos,B,max_seq,heads,dim,topk,scale,sibling);
}

extern "C" __global__ __launch_bounds__(256) void q9_t256r2048(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ k_pool, const float* __restrict__ ks_pool,
    const uint8_t* __restrict__ v_pool, const float* __restrict__ vs_pool,
    const int32_t* __restrict__ indices, __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ slots, const int32_t* __restrict__ pos,
    int B, int max_seq, int heads, int dim, int topk, float scale, int sibling) {
    q9_mqa_body<256,2048,8,0>(Q,k_pool,ks_pool,v_pool,vs_pool,indices,out,slots,pos,B,max_seq,heads,dim,topk,scale,sibling);
}

// Q46 L12. Isolated, one token per expert. No routing, NCCL or server.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using byte = uint8_t;
using bf = __nv_bfloat16;
using Bytes = std::vector<byte>;
extern "C" int encode(const byte*,int,int,byte*);
constexpr int B=8, D=1536, H=7168, F=1920, PROBES=4;
constexpr int RAW=B*H*D/2, MAXS=B*D*H/32;
#define CHECK(e) do { if (!(e)) {fprintf(stderr,"failed at %d: %s\n",__LINE__,#e);exit(1);} } while(0)
#define GPU(e) do { cudaError_t err=(e); if(err!=cudaSuccess){fprintf(stderr,"line %d %s\n",__LINE__,cudaGetErrorString(err)); exit(1);} } while(0)
template<class T> T *alloc(size_t n) {
    T *p; GPU(cudaMalloc(&p,n*sizeof(T))); return p;
}
template<class T> void upload(T *p,const T *data,size_t n) {
    GPU(cudaMemcpy(p,data,n*sizeof(T),cudaMemcpyHostToDevice));
}
struct Input {
    Bytes w1,s1,w2,s2;
    void read(int width) {
        for(auto p:{&w1,&s1,&w2,&s2}) {
            p->resize(D*width/((p==&w1||p==&w2)?2:32));
            CHECK(fread(p->data(),1,p->size(),stdin)==p->size());
        }
    }
};
struct Device {
    byte *w1,*s1,*w2,*s2,*groups,*z1,*z2;
    int n, scale_width;
};
struct Layout {
    Device *meta=alloc<Device>(B);
    byte *w1=alloc<byte>(RAW), *w2=alloc<byte>(RAW);
    byte *s1=alloc<byte>(MAXS), *s2=alloc<byte>(MAXS);
    byte *groups=alloc<byte>(B*H);
    byte *z1=alloc<byte>(MAXS*17/16), *z2=alloc<byte>(MAXS*17/16);
    int max_n=0;
    void load(const std::array<Input,B>& in,int width,int align) {
        Device rows[B];
        int off=0, a=0, b=0;
        max_n=0;
        Bytes temp(D*H/32*17/16);
        for(int e=0;e<B;e++) {
            const auto &x=in[e];
            std::vector<int> ids;
            if(align) {
                byte seen[H/2]={};
                for(int r=0;r<D;r++) for(int j=0;j<H/2;j++) seen[j]|=x.w2[r*H/2+j];
                for(int j=0;j<H;j++) if((seen[j/2]>>((j&1)*4))&7) ids.push_back(j);
            }
            int n=align ? (int(ids.size())+align-1)/align*align : width;
            CHECK(n>0 && n<=width && off+n<=B*H);
            max_n=std::max(n,max_n);
            Device t={w1+off*(D/2),s1+off*(D/32),w2+off*(D/2),s2+e*width*(D/32),
                      groups+off,z1+a,z2+b,n,width/32};
            rows[e]=t;
            if(!align) {
                upload(t.w1,x.w1.data(),x.w1.size()); upload(t.s1,x.s1.data(),x.s1.size());
                upload(t.w2,x.w2.data(),x.w2.size()); upload(t.s2,x.s2.data(),x.s2.size());
            } else {
                Bytes p1(n*(D/2)), q1(n*(D/32),127), p2(n*(D/2)), map(n);
                for(int j=0;j<int(ids.size());j++) {
                    int src=ids[j];
                    memcpy(&p1[j*768],&x.w1[src*768],768);
                    memcpy(&q1[j*48],&x.s1[src*48],48);
                    map[j]=src/32;
                }
                for(int r=0;r<D;r++) for(int j=0;j<int(ids.size());j++) {
                    int src=ids[j];
                    int code=(x.w2[r*H/2+src/2]>>((src&1)*4))&15;
                    p2[r*n/2+j/2]|=code<<((j&1)*4);
                }
                upload(t.w1,p1.data(),p1.size()); upload(t.w2,p2.data(),p2.size());
                upload(t.groups,map.data(),map.size());
                int len=encode(q1.data(),q1.size(),1,temp.data());
                CHECK(len>0); upload(t.z1,temp.data(),len); a+=len;
                len=encode(x.s2.data(),x.s2.size(),1,temp.data());
                CHECK(len>0); upload(t.z2,temp.data(),len); b+=len;
                upload(t.s1,q1.data(),q1.size()); upload(t.s2,x.s2.data(),x.s2.size());
            }
            off+=n;
        }
        upload(meta,rows,B);
    }
};

// A warp expands 64 bytes. Plane stride is 8 bytes, including for constant groups.
__global__ void expand(const Device *d) {
    Device t=d[blockIdx.y];
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x&31;
    int n1=t.n*48/64;
    byte *dst=i<n1?t.s1:t.s2;
    const byte *src=i<n1?t.z1:t.z2;
    if(i>=n1+D*H/32/64) return;
    if(i>=n1)i-=n1;
    unsigned h=reinterpret_cast<const unsigned*>(src)[i];
    int bits=(h>>8)&15;
    const byte *p=src+(h>>12);
    int v0=h&255,v1=v0;
    if(bits==8){ v0=p[lane];v1=p[lane+32]; }
    else {
        for(int b=0;b<bits;b++) {
            v0+=((p[8*b+lane/8]>>(lane%8))&1)<<b;
            v1+=((p[8*b+lane/8+4]>>(lane%8))&1)<<b;
        }
    }
    dst[i*64+lane]=v0; dst[i*64+lane+32]=v1;
}

// A half warp expands 64 bytes. Each lane unpacks one nibble per
// plane into four parallel bytes. No carry can cross a byte boundary.
__global__ void expand4(const Device *d) {
    Device t=d[blockIdx.y];
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/16, lane=threadIdx.x&15;
    int n1=t.n*48/64;
    byte *dst=i<n1?t.s1:t.s2;
    const byte *src=i<n1?t.z1:t.z2;
    if(i>=n1+D*H/32/64) return;
    if(i>=n1)i-=n1;
    unsigned h=reinterpret_cast<const unsigned*>(src)[i];
    int bits=(h>>8)&15;
    const byte *p=src+(h>>12);
    unsigned result=(h&255)*0x01010101u;
    if(bits==8) result=reinterpret_cast<const unsigned*>(p)[lane];
    else {
        #pragma unroll
        for(int b=0;b<4;b++) if(b<bits) {
            unsigned nibble=(p[b*8+lane/2]>>((lane%2)*4))&15;
            result+=((nibble*0x00204081u)&0x01010101u)<<b;
        }
    }
    reinterpret_cast<unsigned*>(dst)[i*16+lane]=result;
}

__device__ __forceinline__ float fp4(unsigned v) {
    // E2M1 magnitude, including the half-step at exponent zero.
    unsigned m=v&7;
    float x=m<2?float(m)*0.5f:__uint_as_float(((m>>1)+126u)<<23 | ((m&1)<<22));
    return (v&8)?-x:x;
}
__device__ __forceinline__ float scale(byte v) {
    return v?__uint_as_float((unsigned)v<<23):__uint_as_float(0x00400000u);
}
__device__ __forceinline__ float2 unpack(unsigned pair) {
    unsigned result;
    asm("{ .reg .b8 a; cvt.u8.u32 a, %1; cvt.rn.f16x2.e2m1x2 %0, a; }"
        : "=r"(result) : "r"(pair));
    return __half22float2(*reinterpret_cast<half2*>(&result));
}

template<bool first,bool mapped,bool hardware=false>
__global__ void project(const Device *meta,const float *x,float *out) {
    int e=blockIdx.y;
    Device t=meta[e];
    int row=blockIdx.x*4+(threadIdx.x>>5);
    int n=first?t.n:D, k=first?D:t.n;
    if(row>=n)return;
    int lane=threadIdx.x&31;
    auto w=reinterpret_cast<const unsigned*>((first?t.w1:t.w2)+row*(k/2));
    const byte *s=first?t.s1+row*48:t.s2+row*t.scale_width;
    x+=e*(first?D:H);
    float acc=0;
    for(int j=lane*8;j<k;j+=256) {
        unsigned codes=w[j/8];
        float f=0;
        if(!mapped)f=scale(s[j/32]);
        if constexpr(hardware) {
            #pragma unroll
            for(int b=0;b<8;b+=2) {
                float2 pair=unpack(codes>>(4*b));
                float a=mapped?scale(s[t.groups[j+b]]):f;
                float z=mapped?scale(s[t.groups[j+b+1]]):f;
                acc=fmaf(x[j+b],pair.x*a,acc);
                acc=fmaf(x[j+b+1],pair.y*z,acc);
            }
        } else {
            #pragma unroll
            for(int b=0;b<8;b++) {
                float sc=mapped?scale(s[t.groups[j+b]]):f;
                acc=fmaf(x[j+b],fp4(codes>>(4*b))*sc,acc);
            }
        }
    }
    for(int b=16;b;b>>=1)acc+=__shfl_xor_sync(0xffffffff,acc,b);
    if(!lane) {
        if(first){float y=16*tanhf(fmaxf(acc,0.0f)/16); acc=y*y;}
        out[e*(first?H:D)+row]=acc;
    }
}

void decompress(Layout &p,bool four=false) {
    int groups=(p.max_n*48+D*224)/64;
    if(four)expand4<<<dim3((groups+15)/16,B),256>>>(p.meta);
    else expand<<<dim3((groups+7)/8,B),256>>>(p.meta);
}
void check_scales(Layout &p,bool four=false) {
    // Compare the entire live output of the GPU decoder with the original scale streams.
    Device rows[B];
    GPU(cudaMemcpy(rows,p.meta,sizeof(rows),cudaMemcpyDeviceToHost));
    Bytes before,after;
    auto collect=[&](Bytes &v){
        for(auto &t:rows) for(int j=0;j<2;j++) {
            int n=j?D*224:t.n*48;
            size_t start=v.size();v.resize(start+n);
            GPU(cudaMemcpy(v.data()+start,j?t.s2:t.s1,n,cudaMemcpyDeviceToHost));
        }
    };
    collect(before);
    GPU(cudaMemset(p.s1,0,MAXS)); GPU(cudaMemset(p.s2,0,MAXS));
    decompress(p,four); collect(after); CHECK(before==after);
}

// Use the actual Q45 cubin for the three operations after tile construction.
struct Production {
    CUmodule mod;
    CUfunction w1,w2,sum;
    int *idx=alloc<int>(B), *one=alloc<int>(B), *count=alloc<int>(1);
    float *weights=alloc<float>(B), *parts=alloc<float>(B*4*D);
    bf *in=alloc<bf>(B*D), *middle=alloc<bf>(B*F), *out=alloc<bf>(B*D);
    explicit Production(const char *file) {
        CHECK(cuModuleLoad(&mod,file)==CUDA_SUCCESS);
        CHECK(cuModuleGetFunction(&w1,mod,"tf_ml5_mxfp4_moe_w1_v3_fused_rot")==CUDA_SUCCESS);
        CHECK(cuModuleGetFunction(&w2,mod,"tf_ml5_mxfp4_moe_w2_v3_sk4")==CUDA_SUCCESS);
        CHECK(cuModuleGetFunction(&sum,mod,"tf_ml5_moe_reduce_slots_f32_to_bf16")==CUDA_SUCCESS);
        int indices[B], ones[B], n=B;
        float wt[B];
        for(int i=0;i<B;i++){indices[i]=i;ones[i]=1;wt[i]=1;}
        upload(idx,indices,B); upload(one,ones,B); upload(count,&n,1); upload(weights,wt,B);
    }
    void run(Layout &p) {
        int depth=F,dim=D,top=1,batch=B,splits=4;
        float clamp=16,inv=1.f/16;
        void *null=nullptr;
        void *a[]={&in,&p.w1,&p.s1,&null,&idx,&zero,&idx,&idx,&one,&count,&middle,&top,&depth,&dim,&clamp,&inv};
        // Every token uses slot zero, with a different expert and tile.
        void *b[]={&middle,&p.w2,&p.s2,&idx,&zero,&idx,&idx,&one,&count,&weights,&parts,&top,&dim,&depth};
        void *c[]={&parts,&idx,&out,&batch,&top,&dim,&splits};
        CHECK(cuLaunchKernel(w1,F/128,B,1,256,1,1,0,0,a,nullptr)==CUDA_SUCCESS);
        CHECK(cuLaunchKernel(w2,D/128,4,B,256,1,1,0,0,b,nullptr)==CUDA_SUCCESS);
        CHECK(cuLaunchKernel(sum,D/256,B,1,256,1,1,0,0,c,nullptr)==CUDA_SUCCESS);
    }
    int *zero=alloc<int>(B);
};

int main(int argc,char **argv) {
    CHECK(argc==3);
    GPU(cudaSetDevice(0));
    cudaDeviceProp dev;
    GPU(cudaGetDeviceProperties(&dev,0));
    fprintf(stderr,"%s SM%d%d\n",dev.name,dev.major,dev.minor);
    Layout full,fixed,compact,padded;
    Production prod(argv[1]);
    GPU(cudaMemset(prod.zero,0,B*sizeof(int)));
    float *x=alloc<float>(B*D), *hidden=alloc<float>(B*H), *out=alloc<float>(B*D);
    constexpr int M=8, R=8;
    const char *names[M]={"native","fixed","raw32","packed32","packed128","q45","vector32","hw32"};
    Layout *layouts[M]={&full,&fixed,&compact,&compact,&padded,&fixed,&compact,&compact};
    auto run=[&](int m) {
        Layout &l=*layouts[m];
        if(m==5){ prod.run(fixed);return; }
        if(m==7) {
            decompress(l,true);
            project<true,false,true><<<dim3(l.max_n/4,B),128>>>(l.meta,x,hidden);
            project<false,true,true><<<dim3(D/4,B),128>>>(l.meta,hidden,out);
            return;
        }
        if(m==3||m==4||m==6)decompress(l,m==6);
        project<true,false><<<dim3(l.max_n/4,B),128>>>(l.meta,x,hidden);
        if(m<2)project<false,false><<<dim3(D/4,B),128>>>(l.meta,hidden,out);
        else project<false,true><<<dim3(D/4,B),128>>>(l.meta,hidden,out);
    };
    cudaEvent_t start,stop;
    GPU(cudaEventCreate(&start)); GPU(cudaEventCreate(&stop));
    puts("group,mode,reference_sq,error_sq,max_abs,unequal,us0,us1,us2,us3,us4,us5,us6,us7");
    for(int g=0;g<atoi(argv[2]);g++) {
        std::array<Input,B> n,t;
        for(int e=0;e<B;e++){n[e].read(H);t[e].read(F);}
        full.load(n,H,0); fixed.load(t,F,0); compact.load(n,H,32); padded.load(n,H,128);
        check_scales(compact); check_scales(padded); check_scales(compact,true);
        double ref2=0,err2[M]={},peak[M]={};
        int unequal[M]={};
        std::vector<float> input(B*D), y(B*D), ref(B*D), raw(B*D);
        std::vector<bf> short_io(B*D);
        for(int probe=0;probe<PROBES;probe++) {
            uint32_t state=42+probe;
            for(int j=0;j<D;j++) {
                state=1664525u*state+1013904223u;
                bf v=__float2bfloat16(float(state>>8)/8388608.0f-1);
                for(int e=0;e<B;e++){input[e*D+j]=__bfloat162float(v);short_io[e*D+j]=v;}
            }
            upload(x,input.data(),input.size()); upload(prod.in,short_io.data(),short_io.size());
            for(int m=0;m<M;m++){
                run(m);
                if(m==5) {
                    GPU(cudaMemcpy(short_io.data(),prod.out,B*D*sizeof(bf),cudaMemcpyDeviceToHost));
                    for(int i=0;i<B*D;i++)y[i]=__bfloat162float(short_io[i]);
                } else GPU(cudaMemcpy(y.data(),out,B*D*sizeof(float),cudaMemcpyDeviceToHost));
                if(!m)ref=y;
                if(m==2)raw=y;
                if(m==3||m==4||m==6||m==7)CHECK(y==raw);
                for(int i=0;i<B*D;i++) {
                    CHECK(std::isfinite(y[i]));
                    if(!m)ref2+=double(ref[i])*ref[i];
                    double d=double(y[i])-ref[i];
                    err2[m]+=d*d; peak[m]=std::max(peak[m],std::abs(d)); unequal[m]+=d!=0;
                }
            }
        }
        CHECK(ref2>0 && err2[3]<ref2*1e-8);
        for(int rep=0;rep<(g?2:24);rep++)for(int m=0;m<M;m++)run(m);
        GPU(cudaDeviceSynchronize());
        double us[M][R];
        for(int rep=0;rep<R;rep++)for(int k=0;k<M;k++) {
            int m=(g+rep+k)%M;
            GPU(cudaEventRecord(start));
            run(m);
            GPU(cudaEventRecord(stop)); GPU(cudaEventSynchronize(stop));
            float ms; GPU(cudaEventElapsedTime(&ms,start,stop)); us[m][rep]=1000.0*ms;
        }
        for(int m=0;m<M;m++) {
            printf("%d,%s,%.14g,%.14g,%.9g,%d",g,names[m],ref2,err2[m],peak[m],unequal[m]);
            for(double v:us[m])printf(",%.4f",v);
            puts("");
        }
        fflush(stdout);
    }
    GPU(cudaDeviceSynchronize());
    return 0;
}

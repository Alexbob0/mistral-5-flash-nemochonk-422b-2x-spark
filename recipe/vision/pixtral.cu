// BF16 Pixtral, 15 blocks per process. Row-major activations, one image at a time.
// Weight staging and tiled attention keep the allocation independent of chat length.
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

using B = __nv_bfloat16;
constexpr int D=2048, F=6144, L=5632, P=14, N=4096, H=16, T=128;
#define CHECK(op) do { auto rc=(op); if(rc!=0){ fprintf(stderr,"vision error %d at %d: %s\n",int(rc),__LINE__,#op); exit(2); }}while(0)
void require(bool ok) {if(!ok){fprintf(stderr,"bad vision input, file or memory budget\n");exit(3);}}
void guard(){
    FILE *f=fopen("/proc/meminfo","r"); require(f);
    char line[192]; long kb=0;
    while(fgets(line,sizeof line,f)) if(sscanf(line,"MemAvailable: %ld",&kb)==1)break;
    fclose(f); require(kb>6*1024*1024);
}
__global__ void patches(const unsigned char* rgb,B* x,int w){
    int p=blockIdx.x,t=threadIdx.x,c=t/(P*P);
    int u=(p%w)*P+t%P,v=(p/w)*P+t/P%P;
    const float mean[]={.48145466f,.4578275f,.40821073f},stddev[]={.26862954f,.26130258f,.27577711f};
    x[p*588+t]=B((rgb[(v*w*P+u)*3+c]/255.f-mean[c])/stddev[c]);
}
template<bool Max=false> __device__ float reduce(float a) {
    __shared__ float r[256];
    int i=threadIdx.x; r[i]=a; __syncthreads();
    for(int j=128;j>0;j>>=1){if(i<j) r[i]=Max?fmaxf(r[i],r[i+j]):r[i]+r[i+j];__syncthreads();}
    float b=r[0];__syncthreads();return b;
}
__global__ void norm(const B*x,const B*w,B*y){
    int b=blockIdx.x*D;float ss=0;
    for(int j=threadIdx.x;j<D;j+=256){float a=x[b+j];ss+=a*a;}
    float k=rsqrtf(reduce(ss)/D+1.e-5f);
    for(int j=threadIdx.x;j<D;j+=256)y[b+j]=B(float(x[b+j])*k*float(w[j]));
}
__global__ void rotate(B* q,B* k,int w){
    int i=blockIdx.x,j=threadIdx.x,d=j%64;
    float angle=(d<32?i/w:i%w)*powf(10000.f,-(2*(d%32)+int(d>=32))/64.f);
    float s=sinf(angle),c=cosf(angle);
    int a=i*D+2*j;
    for(int t=0;t<2;t++){
        B* y=t?k:q;
        float l=y[a],r=y[a+1];y[a]=B(l*c-r*s);y[a+1]=B(l*s+r*c);
    }
}
__global__ void softmax(B*x,int n){
    x+=blockIdx.x*n;float m=-INFINITY;
    for(int j=threadIdx.x;j<n;j+=256)m=fmaxf(m,float(x[j]));
    m=reduce<true>(m);float sum=0;
    for(int j=threadIdx.x;j<n;j+=256)sum+=expf(float(x[j])-m);
    float inv=1.f/reduce(sum);
    for(int j=threadIdx.x;j<n;j+=256)x[j]=B(expf(float(x[j])-m)*inv);
}
__global__ void swiglu(B*x,const B*y,int n){
    int i=blockIdx.x*256+threadIdx.x;if(i>=n)return;
    float a=x[i];x[i]=B(float(y[i])*a/(1.f+expf(-a)));
}
__global__ void merge(const B*x,B*y,int w){
    int p=blockIdx.x,c=threadIdx.x;
    int a=(p/(w/2))*2*w+2*(p%(w/2));
    for(int j=c;j<D;j+=256) for(int t=0;t<4;t++)
        y[(p*D+j)*4+t]=x[(a+(t/2)*w+t%2)*D+j];
}
__global__ void gelu(B*x,int n){
    int i=blockIdx.x*256+threadIdx.x;if(i>=n)return;
    float a=x[i];x[i]=B(.5f*a*(1.f+tanhf(.7978845608f*(a+.044715f*a*a*a))));
}
B* alloc(size_t elements){ B*p;CHECK(cudaMalloc(&p,elements*2));return p; }
cublasHandle_t handle;
const B* source;
size_t offset,extent;
B* stage;
const B* get(size_t elements){
    require(elements<=L*L && offset+elements<=extent);
    CHECK(cudaMemcpy(stage,source+offset,elements*2,cudaMemcpyHostToDevice));
    offset+=elements;return stage;
}
void linear(B*x,B*y,int n,int in,int out,bool residual=false){
    float one=1,add=residual;
    CHECK(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,out,n,in,&one,
        get(size_t(in)*out),CUDA_R_16BF,in,x,CUDA_R_16BF,in,&add,y,CUDA_R_16BF,out,
        CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
}
void attention(B*q,B*k,B*v,B*score,B*y,int n){
    float scale=1.f/sqrtf(128.f),one=1,zero=0;
    for(int b=0;b<n;b+=T){
        int m=(n-b<T?n-b:T);
        CHECK(cublasGemmStridedBatchedEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,n,m,128,&scale,
            k,CUDA_R_16BF,D,128,q+b*D,CUDA_R_16BF,D,128,&zero,score,CUDA_R_16BF,n,n*m,H,
            CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
        softmax<<<H*m,256>>>(score,n);
        CHECK(cublasGemmStridedBatchedEx(handle,CUBLAS_OP_N,CUBLAS_OP_N,128,m,n,&one,
            v,CUDA_R_16BF,D,128,score,CUDA_R_16BF,n,n*m,&zero,y+b*D,CUDA_R_16BF,D,128,H,
            CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
    }
}
int main(int argc,char**argv){
    require(argc==3);int rank=atoi(argv[1]);require(rank==0||rank==1);
    int fd=open(argv[2],O_RDONLY); struct stat st;require(fd>=0&&fstat(fd,&st)==0);
    extent=st.st_size/2;
    source=(B*)mmap(nullptr,st.st_size,PROT_READ,MAP_PRIVATE,fd,0);require(source!=MAP_FAILED);
    guard(); CHECK(cublasCreate(&handle));
    stage=alloc(L*L);
    B*x=alloc(N*D),*y=alloc(N*D),*q=alloc(N*F),*k=alloc(N*F),*v=alloc(N*D);
    B*score=alloc(N*T*H);
    B*cpu=(B*)malloc(N*D*2);require(cpu);
    uint32_t dim[2];
    while(fread(dim,4,2,stdin)==2){
        int w=dim[0],h=dim[1];require(w>=2&&w<=64&&h>=2&&h<=64&&!(w%2||h%2));
        int n=w*h;offset=0;guard();
        size_t sz=rank?n*D*2:n*588;
        require(fread(cpu,1,sz,stdin)==sz);
        if(rank==0){
            CHECK(cudaMemcpy(v,cpu,sz,cudaMemcpyHostToDevice));
            patches<<<n,588>>>((unsigned char*)v,q,w);
            linear(q,y,n,588,D);
            norm<<<n,256>>>(y,get(D),x);
        }else CHECK(cudaMemcpy(x,cpu,sz,cudaMemcpyHostToDevice));
        for(int i=0;i<15;i++){
            if(i%5==0)guard();
            norm<<<n,256>>>(x,get(D),y);
            linear(y,q,n,D,D);linear(y,k,n,D,D);linear(y,v,n,D,D);
            rotate<<<n,1024>>>(q,k,w);
            attention(q,k,v,score,y,n);
            linear(y,x,n,D,D,true);
            norm<<<n,256>>>(x,get(D),y);
            linear(y,q,n,D,F);linear(y,k,n,D,F);
            swiglu<<<(n*F+255)/256,256>>>(q,k,n*F);
            linear(q,x,n,F,D,true);
        }
        size_t bytes=n*D*2;
        B*result=x;
        if(rank){
            norm<<<n,256>>>(x,get(D),y);
            merge<<<n/4,256>>>(y,q,w);
            linear(q,y,n/4,D*4,D);
            linear(y,q,n/4,D,L);
            gelu<<<(n/4*L+255)/256,256>>>(q,n/4*L);
            linear(q,k,n/4,L,L);
            result=k;bytes=n/4*L*2;
        }
        require(offset==extent);CHECK(cudaGetLastError());
        CHECK(cudaMemcpy(cpu,result,bytes,cudaMemcpyDeviceToHost));
        require(fwrite(cpu,1,bytes,stdout)==bytes);fflush(stdout);
    }
}

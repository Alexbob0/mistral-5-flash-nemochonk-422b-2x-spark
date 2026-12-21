#include <math.h>
#include <stdlib.h>
#include <stdint.h>
int encode(const uint8_t*, int, int, uint8_t*);
int decode(const uint8_t*, int, int, uint8_t*);

static float fp4(uint8_t q, uint8_t e) {
    static const float code[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6, 0, -.5f, -1, -1.5f, -2, -3, -4, -6};
    return e == 255 ? NAN : ldexpf(code[q & 15], (int)e - 127);
}
static float hidden(const uint8_t *w, const uint8_t *s, const float *x) {
    float dot = 0;
    for (int j=0;j<1536;j++) dot += fp4(w[j/2]>>((j%2)*4),s[j/32])*x[j];
    if (!isfinite(dot)) return NAN;
    float a = 16*tanhf(fmaxf(0,dot)/16);
    return a*a;
}

#include <stdint.h>
#include <string.h>
// One record per expert. Preserve W2's 224 original row scales and a bitmap.
// Never regroup surviving nibbles under a new scale.
int check(const uint8_t *w1, const uint8_t *s1,const uint8_t *w2,const uint8_t *s2,const uint8_t *mask,
          uint8_t *tmp) {
  int ids[7168],n=0;
  uint8_t seen[3584]={};
  for(int r=0;r<1536;r++)for(int j=0;j<3584;j++)seen[j]|=w2[r*3584+j]&0x77;
  for(int j=0;j<7168;j++){
    int dead=!(seen[j/2] & (7<<((j&1)*4)));
    if(dead!=((mask[j/8]>>(j&7))&1))return -1;
    if(!dead)ids[n++]=j;
  }
  int width=(n+ALIGN-1)&~(ALIGN-1);
  uint8_t *a=tmp,*b=a+768*width,*c=b+48*width,*d=c+768*width,*map=d+224*1536;
  memcpy(map,mask,896);
  for(int k=0;k<n;k++){
    memcpy(a+768*k,w1+768*ids[k],768);
    memcpy(b+48*k,s1+48*ids[k],48);
  }
  memset(a+n*768,0,(width-n)*768);memset(b+n*48,127,(width-n)*48);
  memcpy(d,s2,224*1536);
  for(int r=0;r<1536;r++){
    const uint8_t *src=w2+r*3584;
    uint8_t *out=c+r*width/2;
    memset(out,0,width/2);
    for(int k=0;k<n;k++){
      int j=ids[k];
      out[k/2]|=((src[j/2]>>((j&1)*4))&15)<<((k&1)*4);
    }
  }
  // Independent reconstruction from the bitmap only.
  int k=0;
  for(int j=0;j<7168;j++)if(!((map[j/8]>>(j&7))&1)){
    if(memcmp(a+768*k,w1+768*j,768)||memcmp(b+48*k,s1+48*j,48))return -2;
    k++;
  }
  if(k!=n||memcmp(d,s2,224*1536))return -3;
  for(int r=0;r<1536;r++){
    const uint8_t *in=c+r*width/2,*orig=w2+r*3584;
    int x=0;
    for(int j=0;j<7168;j++){
      int q=(orig[j/2]>>((j&1)*4))&15;
      if((map[j/8]>>(j&7))&1){if(q&7)return -4;continue;}
      if(((in[x/2]>>((x&1)*4))&15)!=q||d[r*224+j/32]!=s2[r*224+j/32]) return -5;
      x++;
    }
    if(x!=n)return -6;
  }

  // Round-trip both scale arrays, then use their decoded values in the compact path.
  uint8_t scratch[365568];
  for(int side=0;side<2;side++) {
    int bytes=side ? 344064 : 48*width;
    uint8_t *scales=side ? d : b;
    int count=encode(scales,bytes,1,scratch);
    if(count<=0)return -7;
    memset(scales,0,bytes);
    if(decode(scratch,count,bytes,scales))return -8;
  }
  float x[1536],full[7168],small[7168];
  uint32_t state=42;
  for(int j=0;j<1536;j++) {
    state=1664525u*state+1013904223u;
    x[j]=(float)(state>>8)/8388608.0f-1.0f;
  }
  for(int j=0;j<7168;j++)full[j]=hidden(w1+j*768,s1+j*48,x);
  int nz=0;
  for(int j=0;j<n;j++){
    small[j]=hidden(a+j*768,b+j*48,x);
    if(small[j]!=full[ids[j]])return -9;
    nz+=small[j]>0;
  }
  if(!nz)return -10;
  int nonzero=0;
  for(int r=0;r<1536;r++){
    float expected=0,actual=0;
    for(int j=0;j<7168;j++)
      expected+=full[j]*fp4(w2[r*3584+j/2]>>((j%2)*4),s2[r*224+j/32]);
    for(int j=0;j<n;j++)
      actual+=small[j]*fp4(c[r*(width/2)+j/2]>>((j%2)*4),d[r*224+ids[j]/32]);
    if(!isfinite(expected)||expected!=actual)return -11;
    nonzero+=actual!=0;
  }
  return nonzero ? n : -12;
}

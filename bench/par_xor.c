#include <dispatch/dispatch.h>
#include <arm_neon.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
enum{IN=12288,R=824,W=IN/32};
static uint32_t*bits; float y[R]; static float x[IN]; static uint32x4_t M[16];
static inline float32x4_t fl(float32x4_t v,uint32x4_t m){return vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(v),m));}
static void rowdot(int r){const uint8_t*row=(const uint8_t*)(bits+r*W);float32x4_t a0=vdupq_n_f32(0),a1=a0,a2=a0,a3=a0;const float*xp=x;
 for(int g=0;g<W*4;g+=2,xp+=16){uint8_t b0=row[g],b1=row[g+1];
  a0=vaddq_f32(a0,fl(vld1q_f32(xp),M[b0&15]));a1=vaddq_f32(a1,fl(vld1q_f32(xp+4),M[b0>>4]));
  a2=vaddq_f32(a2,fl(vld1q_f32(xp+8),M[b1&15]));a3=vaddq_f32(a3,fl(vld1q_f32(xp+12),M[b1>>4]));}
 y[r]=vaddvq_f32(vaddq_f32(vaddq_f32(a0,a1),vaddq_f32(a2,a3)));}
typedef struct{int chunk;}C;
static void body(void*c,size_t i){int ch=((C*)c)->chunk;int lo=i*ch,hi=lo+ch;if(hi>R)hi=R;for(int r=lo;r<hi;r++)rowdot(r);}
int main(){bits=malloc(4*R*W);for(int i=0;i<R*W;i++)bits[i]=rand()^(rand()<<16);for(int i=0;i<IN;i++)x[i]=rand()%100;
for(int b=0;b<16;b++){uint32_t v[4];for(int j=0;j<4;j++)v[j]=(b>>j&1)?0x80000000u:0;M[b]=vld1q_u32(v);}
double t=now();for(int k=0;k<200;k++)body(&(C){R},0);double dt=(now()-t)/200;printf("serial: %.1f us -> %.2f inputs/ns\n",dt*1e6,(double)R*IN/dt/1e9);
for(int chunk=4;chunk<=R;chunk*=2){C c={chunk};int n=(R+chunk-1)/chunk;t=now();for(int k=0;k<200;k++)dispatch_apply_f(n,dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE,0),&c,body);dt=(now()-t)/200;float s=0;for(int r=0;r<R;r++)s+=y[r];printf("[%g] chunk %4d (%3d pieces): %.1f us -> %.2f inputs/ns\n",s,chunk,n,dt*1e6,(double)R*IN/dt/1e9);}}

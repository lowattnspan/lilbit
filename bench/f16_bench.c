// f32 (nibble masks), f32 (byte masks), f16 (byte masks, f32 every 16 bytes): one 4096 -> 544 V side, one thread.
#include <arm_neon.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
enum{IN=4096,R=544,W=IN/32,NB=IN/8};
static uint32x4_t M4[16]; static uint32x4x2_t M8[256]; static uint16x8_t H8[256];
static inline float32x4_t fl(float32x4_t v,uint32x4_t m){return vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(v),m));}
static void k_nib(const uint8_t*bits,const float*x,float*y){for(int r=0;r<R;r++){const uint8_t*row=bits+r*NB;float32x4_t a0=vdupq_n_f32(0),a1=a0,a2=a0,a3=a0;const float*xp=x;for(int g=0;g<NB;g+=2,xp+=16){uint8_t b0=row[g],b1=row[g+1];a0=vaddq_f32(a0,fl(vld1q_f32(xp),M4[b0&15]));a1=vaddq_f32(a1,fl(vld1q_f32(xp+4),M4[b0>>4]));a2=vaddq_f32(a2,fl(vld1q_f32(xp+8),M4[b1&15]));a3=vaddq_f32(a3,fl(vld1q_f32(xp+12),M4[b1>>4]));}y[r]=vaddvq_f32(vaddq_f32(vaddq_f32(a0,a1),vaddq_f32(a2,a3)));}}
static void k_byte(const uint8_t*bits,const float*x,float*y){for(int r=0;r<R;r++){const uint8_t*row=bits+r*NB;float32x4_t a0=vdupq_n_f32(0),a1=a0,a2=a0,a3=a0;const float*xp=x;for(int g=0;g<NB;g+=2,xp+=16){uint32x4x2_t m0=M8[row[g]],m1=M8[row[g+1]];a0=vaddq_f32(a0,fl(vld1q_f32(xp),m0.val[0]));a1=vaddq_f32(a1,fl(vld1q_f32(xp+4),m0.val[1]));a2=vaddq_f32(a2,fl(vld1q_f32(xp+8),m1.val[0]));a3=vaddq_f32(a3,fl(vld1q_f32(xp+12),m1.val[1]));}y[r]=vaddvq_f32(vaddq_f32(vaddq_f32(a0,a1),vaddq_f32(a2,a3)));}}
static void k_f16(const uint8_t*bits,const float16_t*x,float*y){for(int r=0;r<R;r++){const uint8_t*row=bits+r*NB;float32x4_t acc=vdupq_n_f32(0);const float16_t*xp=x;
 for(int g=0;g<NB;g+=16){float16x8_t h0=vdupq_n_f16(0),h1=h0,h2=h0,h3=h0;
  for(int k=0;k<16;k+=4,xp+=32){
   h0=vaddq_f16(h0,vreinterpretq_f16_u16(veorq_u16(vreinterpretq_u16_f16(vld1q_f16(xp)),H8[row[g+k]])));
   h1=vaddq_f16(h1,vreinterpretq_f16_u16(veorq_u16(vreinterpretq_u16_f16(vld1q_f16(xp+8)),H8[row[g+k+1]])));
   h2=vaddq_f16(h2,vreinterpretq_f16_u16(veorq_u16(vreinterpretq_u16_f16(vld1q_f16(xp+16)),H8[row[g+k+2]])));
   h3=vaddq_f16(h3,vreinterpretq_f16_u16(veorq_u16(vreinterpretq_u16_f16(vld1q_f16(xp+24)),H8[row[g+k+3]])));}
  float16x8_t s=vaddq_f16(vaddq_f16(h0,h1),vaddq_f16(h2,h3));acc=vaddq_f32(acc,vcvt_f32_f16(vget_low_f16(s)));acc=vaddq_f32(acc,vcvt_high_f32_f16(s));}
 y[r]=vaddvq_f32(acc);}}
int main(){uint8_t*bits=malloc(R*NB);float*x=malloc(4*IN);float16_t*xh=malloc(2*IN);float*y1=malloc(4*R),*y2=malloc(4*R),*y3=malloc(4*R);srand(3);
for(int i=0;i<R*NB;i++)bits[i]=rand();for(int i=0;i<IN;i++){x[i]=((rand()%20001)-10000)/1000.f;xh[i]=(float16_t)x[i];}
for(int b=0;b<256;b++){uint32_t v[8];uint16_t h[8];for(int j=0;j<8;j++){v[j]=(b>>j&1)?0x80000000u:0;h[j]=(b>>j&1)?0x8000:0;}M8[b].val[0]=vld1q_u32(v);M8[b].val[1]=vld1q_u32(v+4);H8[b]=vld1q_u16(h);if(b<16)M4[b]=vld1q_u32(v);}
int reps=500;double t;
t=now();for(int k=0;k<reps;k++)k_nib(bits,x,y1);double a=(now()-t)/reps;
t=now();for(int k=0;k<reps;k++)k_byte(bits,x,y2);double b=(now()-t)/reps;
t=now();for(int k=0;k<reps;k++)k_f16(bits,xh,y3);double c=(now()-t)/reps;
double e2=0,e3=0,mag=0;for(int r=0;r<R;r++){double d=y1[r]-y2[r];e2=fmax(e2,fabs(d));d=y1[r]-y3[r];e3=fmax(e3,fabs(d));mag=fmax(mag,fabs(y1[r]));}
printf("f32 nibble %.1f us (%.1f in/ns) | f32 byte %.1f us (%.1f in/ns, max err %.2g) | f16 %.1f us (%.1f in/ns, max err %.2g of max %.1f)\n",a*1e6,R*IN/a/1e9,b*1e6,R*IN/b/1e9,e2,c*1e6,R*IN/c/1e9,e3,mag);}

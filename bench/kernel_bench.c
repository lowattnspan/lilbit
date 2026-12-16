// Single-thread throughput of +-1 matvec kernels on one 4096 -> 544 shape (a q_proj V side).
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <arm_neon.h>
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
enum{IN=4096,R=544,W=IN/32};
static float lut[IN/8*256];
static void build(const float*x){for(int g=0;g<IN/8;g++){float lo[16],hi[16];for(int b=0;b<16;b++){float a=0,z=0;for(int j=0;j<4;j++){a+=(b>>j&1)?-x[8*g+j]:x[8*g+j];z+=(b>>j&1)?-x[8*g+4+j]:x[8*g+4+j];}lo[b]=a;hi[b]=z;}float*t=lut+g*256;for(int h=0;h<16;h++)for(int b=0;b<16;b++)t[h*16+b]=lo[b]+hi[h];}}
static void mv_lut(const uint32_t*bits,float*y){for(int r=0;r<R;r++){const uint8_t*row=(const uint8_t*)(bits+r*W);const float*t=lut;float a0=0,a1=0,a2=0,a3=0;for(int g=0;g<W*4;g+=4,t+=1024){a0+=t[row[g]];a1+=t[256+row[g+1]];a2+=t[512+row[g+2]];a3+=t[768+row[g+3]];}y[r]=a0+a1+a2+a3;}}
// NEON: sign flip by xor with a mask built from 4 bits
static uint32x4_t M[16];
static void mv_xor(const uint32_t*bits,const float*x,float*y){for(int r=0;r<R;r++){const uint8_t*row=(const uint8_t*)(bits+r*W);float32x4_t a0=vdupq_n_f32(0),a1=a0,a2=a0,a3=a0;const float*xp=x;for(int g=0;g<W*4;g++,xp+=8){uint8_t b=row[g];a0=vaddq_f32(a0,vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(vld1q_f32(xp)),M[b&15])));a1=vaddq_f32(a1,vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(vld1q_f32(xp+4)),M[b>>4])));}y[r]=vaddvq_f32(vaddq_f32(vaddq_f32(a0,a1),vaddq_f32(a2,a3)));}}
int main(){uint32_t*bits=malloc(4*R*W);float*x=malloc(4*IN),*y=malloc(4*R),*y2=malloc(4*R);srand(1);for(int i=0;i<R*W;i++)bits[i]=rand()^(rand()<<16);for(int i=0;i<IN;i++)x[i]=(rand()%2000-1000)/1000.f;
for(int b=0;b<16;b++){uint32_t v[4];for(int j=0;j<4;j++)v[j]=(b>>j&1)?0x80000000u:0;M[b]=vld1q_u32(v);}
int reps=400;double t=now();for(int k=0;k<reps;k++)build(x);double tb=(now()-t)/reps;
t=now();for(int k=0;k<reps;k++)mv_lut(bits,y);double tl=(now()-t)/reps;
t=now();for(int k=0;k<reps;k++)mv_xor(bits,x,y2);double tx=(now()-t)/reps;
double md=0;for(int r=0;r<R;r++){double d=y[r]-y2[r];if(d<0)d=-d;if(d>md)md=d;}
printf("lut build %.1f us, lut mv %.1f us (%.2f lookups/ns), xor mv %.1f us (%.2f inputs/ns), max diff %.2g\n",tb*1e6,tl*1e6,R*W*4/tl/1e9,tx*1e6,(double)R*IN/tx/1e9,md);}

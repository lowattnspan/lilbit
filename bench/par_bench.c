#include <dispatch/dispatch.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
enum{IN=12288,R=824,W=IN/32};
static float lut[IN/8*256]; static uint32_t*bits; float y[R];
typedef struct{int chunk;}C;
static void body(void*c,size_t i){int ch=((C*)c)->chunk;int lo=i*ch,hi=lo+ch;if(hi>R)hi=R;for(int r=lo;r<hi;r++){const uint8_t*row=(const uint8_t*)(bits+r*W);const float*t=lut;float a0=0,a1=0,a2=0,a3=0;for(int g=0;g<W*4;g+=4,t+=1024){a0+=t[row[g]];a1+=t[256+row[g+1]];a2+=t[512+row[g+2]];a3+=t[768+row[g+3]];}y[r]=a0+a1+a2+a3;}}
int main(){bits=malloc(4*R*W);for(int i=0;i<R*W;i++)bits[i]=rand()^(rand()<<16);for(int i=0;i<IN/8*256;i++)lut[i]=rand()%100;
for(int chunk=1;chunk<=R;chunk*=4){C c={chunk};int n=(R+chunk-1)/chunk;double t=now();for(int k=0;k<200;k++)dispatch_apply_f(n,dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE,0),&c,body);double dt=(now()-t)/200;float s=0;for(int r=0;r<R;r++)s+=y[r];printf("[%g] chunk %4d (%3d pieces): %.1f us -> %.2f lookups/ns\n",s,chunk,n,dt*1e6,(double)R*W*4/dt/1e9);}}

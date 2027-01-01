// best path through a graph of states. B: score[T][n]; into[]/cost[]: where each state can come from (from[j]..from[j+1]); staying is free
#include <stdlib.h>
#include <string.h>
float best(int T,int n,const float*B,const int*from,const int*into,const float*cost,const float*start,const float*end,int*out){
  float*d=malloc(8*n),*e=d+n,s=0;int*bp=malloc(4L*T*n);
  for(int j=0;j<n;j++)d[j]=start[j]+B[j];
  for(int t=1;t<T;t++){const float*b=B+(long)t*n;int*q=bp+(long)t*n;for(int j=0;j<n;j++){float m=d[j];int k=j;for(int i=from[j];i<from[j+1];i++){float v=d[into[i]]+cost[i];if(v>m){m=v;k=into[i];}}e[j]=m+b[j];q[j]=k;}float*x=d;d=e;e=x;}
  int j=0;for(int i=1;i<n;i++)if(d[i]+end[i]>d[j]+end[j])j=i;s=d[j]+end[j];for(int t=T-1;t>=0;t--){out[t]=j;if(t)j=bp[(long)t*n+j];}
  free(d<e?d:e);free(bp);return s;}

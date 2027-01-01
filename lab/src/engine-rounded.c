// Pocket TTS inference in one small WebAssembly file. No libc, one voice, one stream.
// Everything (attention, causal convolutions, upsampling) is a matrix-vector product over float32 SIMD.
#include <wasm_simd128.h>
typedef float f; typedef v128_t V;
#define X(n) __attribute__((export_name(#n)))
#define LD wasm_v128_load
#define ST wasm_v128_store
#define MUL wasm_f32x4_mul
#define ADD wasm_f32x4_add
#define SUB wasm_f32x4_sub
#define K wasm_f32x4_splat
extern unsigned char __heap_base; static unsigned long top;
void *memset(void *d,int c,unsigned long n){__builtin_memset(d,c,n);return d;}
void *memcpy(void *d,const void *s,unsigned long n){__builtin_memcpy(d,s,n);return d;}
void *memmove(void *d,const void *s,unsigned long n){__builtin_memmove(d,s,n);return d;}
X(alloc) void *alloc(unsigned long n){if(!top)top=((unsigned long)&__heap_base+63)&~63ul;void *p=(void*)top;top+=(n+63)&~63ul;
  unsigned long have=__builtin_wasm_memory_size(0)*65536ul;if(top>have&&__builtin_wasm_memory_grow(0,(top-have+65535)/65536)==(unsigned long)-1)__builtin_trap();
  memset(p,0,n);return p;}
static f *F(int n){return alloc((n+4)*4ul);}
static f sum(V a){return wasm_f32x4_extract_lane(a,0)+wasm_f32x4_extract_lane(a,1)+wasm_f32x4_extract_lane(a,2)+wasm_f32x4_extract_lane(a,3);}
static f sqf(f x){return __builtin_sqrtf(x);}
// ---- math
static V vexp(V x){x=wasm_f32x4_min(wasm_f32x4_max(x,K(-87.f)),K(88.f));
  V n=wasm_f32x4_nearest(MUL(x,K(1.44269504f)));x=SUB(x,MUL(n,K(.693359375f)));x=SUB(x,MUL(n,K(-2.12194440e-4f)));
  V y=K(1.9875691500e-4f);y=ADD(MUL(y,x),K(1.3981999507e-3f));y=ADD(MUL(y,x),K(8.3334519073e-3f));y=ADD(MUL(y,x),K(4.1665795894e-2f));y=ADD(MUL(y,x),K(1.6666665459e-1f));y=ADD(MUL(y,x),K(5.0000001201e-1f));
  V z=MUL(x,x);y=ADD(ADD(MUL(y,z),x),K(1.f));
  return MUL(y,wasm_i32x4_shl(wasm_i32x4_add(wasm_i32x4_trunc_sat_f32x4(n),wasm_i32x4_splat(127)),23));}
static f sexp(f x){return wasm_f32x4_extract_lane(vexp(K(x)),0);}
static void sincos1(double a,f *s,f *c){double t=6.283185307179586;a-=t*__builtin_floor(a/t+.5);double q=a*a,S=a,C=1,u=a,v=1;for(int i=1;i<13;i++){v*=-q/((2*i-1)*(2*i));C+=v;u*=-q/((2*i)*(2*i+1));S+=u;}*s=(f)S;*c=(f)C;}
static void elu(f *x,int n){V one=K(1),z=K(0);for(int i=0;i<n;i+=4){V a=LD(x+i),m=wasm_f32x4_gt(a,z);ST(x+i,wasm_v128_bitselect(a,SUB(vexp(wasm_f32x4_min(a,z)),one),m));}}
static void silu(f *x,int n){for(int i=0;i<n;i+=4){V a=LD(x+i);ST(x+i,wasm_f32x4_div(a,ADD(K(1),vexp(wasm_f32x4_neg(a)))));}}
static void gelu(f *x,int n){for(int i=0;i<n;i+=4){V a=LD(x+i),u=MUL(K(.7978845608f),ADD(a,MUL(K(.044715f),MUL(a,MUL(a,a)))));
  ST(x+i,wasm_f32x4_div(a,ADD(K(1),vexp(MUL(K(-2),u)))));}} // .5*(1+tanh u) = 1/(1+e^-2u)
static f dot(const f *a,const f *b,int n){V s=K(0),t=K(0);int i=0;for(;i+8<=n;i+=8){s=ADD(s,MUL(LD(a+i),LD(b+i)));t=ADD(t,MUL(LD(a+i+4),LD(b+i+4)));}f r=sum(ADD(s,t));for(;i<n;i++)r+=a[i]*b[i];return r;}
static void mv(const f *w,const f *b,const f *x,f *y,int out,int in){int o=0;
  for(;o+4<=out;o+=4){const f *p=w+o*in,*q=p+in,*r=q+in,*s=r+in;V A=K(0),B=A,C=A,D=A;int i=0;
    for(;i+4<=in;i+=4){V v=LD(x+i);A=ADD(A,MUL(v,LD(p+i)));B=ADD(B,MUL(v,LD(q+i)));C=ADD(C,MUL(v,LD(r+i)));D=ADD(D,MUL(v,LD(s+i)));}
    f a=sum(A),c=sum(B),d=sum(C),e=sum(D);for(;i<in;i++){a+=x[i]*p[i];c+=x[i]*q[i];d+=x[i]*r[i];e+=x[i]*s[i];}
    y[o]=a;y[o+1]=c;y[o+2]=d;y[o+3]=e;}
  for(;o<out;o++)y[o]=dot(w+o*in,x,in);
  if(b)for(o=0;o<out;o++)y[o]+=b[o];}
static void norm(const f *x,f *y,const f *w,const f *b,int n,f eps){f m=0,v=0;for(int i=0;i<n;i++)m+=x[i];m/=n;for(int i=0;i<n;i++){f d=x[i]-m;v+=d*d;}f s=1/sqf(v/n+eps);for(int i=0;i<n;i++){y[i]=(x[i]-m)*s;if(w)y[i]=y[i]*w[i]+b[i];}}
static int ab; X(setbits) void setbits(int b){ab=b;}
static f qx[8192] __attribute__((aligned(16)));
// round the input vector to `ab` bits (Gaussian-optimal uniform step), then multiply: what a font's lookup rules would see
static void mq(const f *w,const f *b,const f *x,f *y,int out,int in){if(!ab){mv(w,b,x,y,out,in);return;}
  f v=0;for(int i=0;i<in;i++)v+=x[i]*x[i];v=sqf(v/in)+1e-9f;
  if(ab==1){f m=0;for(int i=0;i<in;i++)m+=x[i]<0?-x[i]:x[i];m/=in;for(int i=0;i<in;i++)qx[i]=x[i]<0?-m:m;}
  else{int L=(1<<(ab-1))-1;f mx=0;for(int i=0;i<in;i++){f a=x[i]<0?-x[i]:x[i];if(a>mx)mx=a;}f st=mx/L,be=1e30f;for(int g=0;g<16;g++){f s_=mx/L*(1-g*.055f),e=0;for(int i=0;i<in;i++){f k=__builtin_rintf(x[i]/s_);if(k>L)k=L;if(k<-L)k=-L;k=k*s_-x[i];e+=k*k;}if(e<be){be=e;st=s_;}}for(int i=0;i<in;i++){f k=__builtin_rintf(x[i]/st);if(k>L)k=L;if(k<-L)k=-L;qx[i]=k*st;}}
  mv(w,b,qx,y,out,in);}
// ---- weights, in the order font.py writes them
static f **T; static int ti; static f *nx(void){return T[ti++];}
X(unpack) void unpack(const f *sc,const signed char *q,f *o,int rows,int cols){for(int r=0;r<rows;r++)for(int c=0;c<cols;c++)o[r*cols+c]=q[r*cols+c]*sc[r];}
// ---- transformer, one position at a time
typedef struct{f *n1w,*n1b,*ip,*op,*s1,*n2w,*n2b,*l1,*l2,*s2,*kc,*vc;}Layer;
typedef struct{int d,H,L,A,G,ff,ctx,cap,dh,pos;Layer l[24];f *t1,*t2,*sc,*rs,*rc;}Tr;
static Tr LM,DT; static int txt0,txtn; static f *att;
static void trinit(Tr *t,int d,int H,int L,int A,int G,int ff,int ctx,int cap,int ls){t->d=d;t->H=H;t->L=L;t->A=A;t->G=G;t->ff=ff;t->ctx=ctx;t->cap=cap;t->dh=A/H;t->pos=0;
  for(int i=0;i<L;i++){Layer *l=t->l+i;l->n1w=nx();l->n1b=nx();l->ip=nx();l->op=nx();l->s1=ls?nx():0;l->n2w=nx();l->n2b=nx();l->l1=nx();l->l2=nx();l->s2=ls?nx():0;l->kc=F(G*cap*t->dh);l->vc=F(G*cap*t->dh);}
  t->t1=F(d+A+2*G*t->dh+ff);t->t2=F(d+A+2*G*t->dh+ff);t->sc=F(cap);t->rs=F(t->dh/2);t->rc=F(t->dh/2);}
static void rope(f *x,const f *s,const f *c,int n){for(int i=0;i<n;i++){f a=x[2*i],b=x[2*i+1];x[2*i]=a*c[i]-b*s[i];x[2*i+1]=a*s[i]+b*c[i];}}
#define MM(...) (t==&LM?mq(__VA_ARGS__):mv(__VA_ARGS__))
static void step(Tr *t,f *x){int d=t->d,dh=t->dh,cap=t->cap,p=t->pos,n=p+1;if(t->ctx&&n>t->ctx)n=t->ctx;
  double fr=1,mul=__builtin_sqrt(1);{ // 10000^(-2/dh)
    f e=sexp(-9.210340371976184f*2/dh);(void)mul;fr=1;double E=e;
    // refine: iterate Newton on E^(dh/2)=1e-4 so long positions keep their phase
    for(int k=0;k<4;k++){double pw=1;for(int j=0;j<dh/2-1;j++)pw*=E;double g=pw*E-1e-4;E-=g/((dh/2)*pw);}
    for(int i=0;i<dh/2;i++){sincos1(p*fr,t->rs+i,t->rc+i);fr*=E;}}
  int w=t->ctx?p%cap:p;
  for(int i=0;i<t->L;i++){Layer *l=t->l+i;f *a=t->t1,*b=t->t2;
    norm(x,a,l->n1w,l->n1b,d,1e-5f);MM(l->ip,0,a,b,t->A+2*t->G*dh,d);
    f *q=b,*k=b+t->A,*v=k+t->G*dh;
    for(int g=0;g<t->G;g++){rope(k+g*dh,t->rs,t->rc,dh/2);memcpy(l->kc+(g*cap+w)*dh,k+g*dh,dh*4);memcpy(l->vc+(g*cap+w)*dh,v+g*dh,dh*4);}
    f *o=a;memset(o,0,t->A*4);f is=1/sqf(dh);
    for(int h=0;h<t->H;h++){int g=h/(t->H/t->G);const f *kc=l->kc+g*cap*dh,*vc=l->vc+g*cap*dh;f *s=t->sc,mx=-1e30f;rope(q+h*dh,t->rs,t->rc,dh/2);
      for(int j=0;j<n;j++){s[j]=dot(q+h*dh,kc+j*dh,dh)*is;if(s[j]>mx)mx=s[j];}
      V M=K(mx),S=K(0);for(int j=n;j<((n+3)&~3);j++)s[j]=-1e30f;
      for(int j=0;j<n;j+=4){V e=vexp(SUB(LD(s+j),M));ST(s+j,e);}
      f z=0;for(int j=0;j<n;j++)z+=s[j];z=1/z;f *oh=o+h*dh;(void)S;
      for(int j=0;j<n;j++){V c=K(s[j]*z);const f *vv=vc+j*dh;for(int e=0;e<dh;e+=4)ST(oh+e,ADD(LD(oh+e),MUL(c,LD(vv+e))));}
      if(t==&LM&&txtn)for(int j=0;j<txtn;j++)att[(i*t->H+h)*512+j]=s[txt0+j]*z;}
    MM(l->op,0,o,b,d,t->A);for(int j=0;j<d;j++)x[j]+=l->s1?b[j]*l->s1[j]:b[j];
    norm(x,a,l->n2w,l->n2b,d,1e-5f);MM(l->l1,0,a,b,t->ff,d);gelu(b,t->ff);MM(l->l2,0,b,a,d,t->ff);for(int j=0;j<d;j++)x[j]+=l->s2?a[j]*l->s2[j]:a[j];}
  t->pos++;}
// ---- causal convolutions: keep `k-1` past frames in front of the input buffer
typedef struct{f *w,*b,*buf;int in,out,k,s,tr;}Conv; // tr: transposed, w is [s*out, 2*in]
static void cinit(Conv *c,int in,int out,int k,int s,int tr,int maxT){c->w=nx();c->b=nx();c->in=in;c->out=out;c->k=tr?2:k;c->s=s;c->tr=tr;c->buf=F((maxT+c->k)*in);}
static void conv(Conv *c,const f *x,f *y,int T){int p=(c->k-1)*c->in;memcpy(c->buf+p,x,T*c->in*4ul);int o=c->tr?c->s*c->out:c->out;
  for(int t=0;t<T;t++){f *z=y+t*o;mv(c->w,c->tr?0:c->b,c->buf+t*c->in,z,o,c->k*c->in);if(c->tr)for(int j=0;j<c->s;j++)for(int i=0;i<c->out;i++)z[j*c->out+i]+=c->b[i];}
  memmove(c->buf,c->buf+T*c->in,p*4ul);}
static struct{int ld,z,fd,fn,ft,rank,nf;f *emb,*prj,*bos,*std,*mean,*inl,*onw,*onb,*zp,*ew,*eb,*cw,*cb,*iw,*ib,*r[8][8],*fa,*fab,*fl,*flb,*qp,*up;}M;
static Conv C0,CT[3],C3[3],C1[3],CL; static f *upv,*A1,*A2,*A3,*xx,*yy,*zz,*uu,*lat,*pcm,*tmp;
static const int R[3]={6,5,4};
// cfg: d H L A G ff z fd fn ft rank nf mlayers cap
X(init) void init(const int *c,f **t){T=t;ti=0;M.ld=32;M.z=c[6];M.fd=c[7];M.fn=c[8];M.ft=c[9];M.rank=c[10];M.nf=c[11];
  M.emb=nx();M.prj=M.rank?nx():0;M.bos=nx();M.std=nx();M.mean=nx();M.inl=nx();trinit(&LM,c[0],c[1],c[2],c[3],c[4],c[5],0,c[13],0);
  M.onw=nx();M.onb=nx();M.zp=nx();M.ew=nx();M.eb=nx();M.cw=nx();M.cb=nx();M.iw=nx();M.ib=nx();
  for(int i=0;i<M.fn;i++)for(int j=0;j<8;j++)M.r[i][j]=nx();
  M.fa=nx();M.fab=nx();M.fl=nx();M.flb=nx();M.qp=nx();M.up=nx();trinit(&DT,128,4,c[12],128,4,384,50,50,1);
  int n=M.nf*8,L=16;cinit(&C0,128,n,3,1,0,L);
  for(int i=0;i<3;i++){cinit(CT+i,n,n/2,2,R[i],1,L);L*=R[i];n/=2;cinit(C3+i,n,n/2,3,1,0,L);cinit(C1+i,n/2,n,1,1,0,L);}
  cinit(&CL,n,1,3,1,0,L);
  upv=F(128);A1=F(1920*M.nf*2);A2=F(1920*M.nf*2);A3=F(1920*M.nf*2);xx=F(1024);yy=F(1024);zz=F(1024);uu=F(4096);tmp=F(4096);lat=F(32);pcm=F(1920);att=F(24*16*512);}
X(kv) f *kv(int layer,int isv){return isv?LM.l[layer].vc:LM.l[layer].kc;}
X(latp) f *latp(void){return lat;} X(pcmp) f *pcmp(void){return pcm;} X(attp) f *attp(void){return att;}
X(setpos) void setpos(int p){LM.pos=p;txtn=0;}
X(getpos) int getpos(void){return LM.pos;}
X(text) void text(const int *ids,int n){txt0=LM.pos;txtn=0;for(int i=0;i<n;i++){if(M.rank)mv(M.prj,0,M.emb+ids[i]*M.rank,xx,LM.d,M.rank);else memcpy(xx,M.emb+ids[i]*LM.d,LM.d*4);step(&LM,xx);}txtn=n<512?n:512;}
// feed the last latent (or BOS), get the end-of-speech score; the next latent lands in lat, sampled from the noise put there
X(frame) f frame(const f *prev,int isbos,int sample){int d=LM.d,D=M.fd;mv(M.inl,0,isbos?M.bos:prev,xx,d,32);step(&LM,xx);if(!sample)return 0;
  norm(xx,yy,M.onw,M.onb,d,1e-5f);mq(M.zp,0,yy,zz,M.z,d);f eos=dot(M.ew,zz,M.z)+M.eb[0];
  f *x=xx,*c=yy,*a=uu,*h=tmp,*g=tmp+1024;mv(M.iw,M.ib,lat,x,D,32);mq(M.cw,M.cb,zz,c,D,M.z);silu(c,D);
  for(int i=0;i<M.fn;i++){f **r=M.r[i];mq(r[6],r[7],c,a,3*D,D);norm(x,h,r[0],r[1],D,1e-6f);for(int j=0;j<D;j++)h[j]=h[j]*(1+a[D+j])+a[j];
    mq(r[2],r[3],h,g,D,D);silu(g,D);mq(r[4],r[5],g,h,D,D);for(int j=0;j<D;j++)x[j]+=a[2*D+j]*h[j];}
  mv(M.fa,M.fab,c,a,2*D,D);norm(x,h,0,0,D,1e-6f);for(int j=0;j<D;j++)h[j]=h[j]*(1+a[D+j])+a[j];mv(M.fl,M.flb,h,g,32,D);
  for(int j=0;j<32;j++)lat[j]=g[j]+(M.ft?lat[j]:0);return eos;}
X(resetdec) void resetdec(void){DT.pos=0;memset(upv,0,512);Conv *a[]={&C0,CT,CT+1,CT+2,C3,C3+1,C3+2,&CL};for(int i=0;i<8;i++)memset(a[i]->buf,0,(a[i]->k-1)*a[i]->in*4ul);}
// one latent -> 1920 samples (80 ms at 24 kHz)
X(decode) void decode(const f *l){f u[32] __attribute__((aligned(16)));for(int i=0;i<32;i++)u[i]=l[i]*M.std[i]+M.mean[i];mv(M.qp,0,u,yy,128,32);
  for(int t=0;t<16;t++){f *x=A1+t*128;for(int c=0;c<128;c++)x[c]=yy[c]*M.up[c*32+t]+upv[c]*M.up[c*32+16+t];step(&DT,x);}memcpy(upv,yy,512);
  int n=M.nf*8,L=16;conv(&C0,A1,A2,L);
  for(int i=0;i<3;i++){elu(A2,L*n);conv(CT+i,A2,A1,L);L*=R[i];n/=2;memcpy(A2,A1,L*n*4ul);elu(A2,L*n);conv(C3+i,A2,A3,L);elu(A3,L*n/2);conv(C1+i,A3,A2,L);for(int j=0;j<L*n;j++)A2[j]+=A1[j];}
  elu(A2,L*n);conv(&CL,A2,pcm,L);}

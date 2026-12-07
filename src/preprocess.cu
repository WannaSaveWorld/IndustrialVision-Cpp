#include "iv/preprocess.hpp"
namespace iv {
__global__ void fused(const unsigned char* src,int stride,Transform t,float* dst){
    int idx=blockIdx.x*blockDim.x+threadIdx.x,plane=t.size*t.size;
    if(idx>=plane)return;
    int x=idx%t.size-t.pad_x,y=idx/t.size-t.pad_y;
    if(x<0||y<0||x>=t.resized_w||y>=t.resized_h){for(int c=0;c<3;++c)dst[c*plane+idx]=114.f/255;return;}
    float sx=(x+.5f)*t.width/t.resized_w-.5f,sy=(y+.5f)*t.height/t.resized_h-.5f;
    sx=fminf(fmaxf(sx,0),float(t.width-1));sy=fminf(fmaxf(sy,0),float(t.height-1));
    int x0=int(floorf(sx)),y0=int(floorf(sy)),x1=min(x0+1,t.width-1),y1=min(y0+1,t.height-1);
    float ax=sx-x0,ay=sy-y0;
    for(int c=0;c<3;++c){int b=2-c;
        float v=(1-ay)*((1-ax)*src[y0*stride+3*x0+b]+ax*src[y0*stride+3*x1+b])
                   +ay*((1-ax)*src[y1*stride+3*x0+b]+ax*src[y1*stride+3*x1+b]);
        // CPU reference resizes uint8 first; match quantization to within one intensity level.
        dst[c*plane+idx]=floorf(v+.5f)/255.f;
    }
}
void preprocess_cuda(const unsigned char* bgr,int stride,const Transform& t,float* out,cudaStream_t stream){
    fused<<<(t.size*t.size+255)/256,256,0,stream>>>(bgr,stride,t,out);check(cudaGetLastError());
}
}

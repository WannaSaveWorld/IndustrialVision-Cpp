#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace iv {
struct Transform { int width,height,size,resized_w,resized_h,pad_x,pad_y; float scale; };
struct Detection { float x1,y1,x2,y2,score; int label; };
inline Transform transform(int w,int h,int size) {
    if(w<=0||h<=0||size<=0)throw std::invalid_argument("invalid image dimensions");
    double ratio=std::min(double(size)/w,double(size)/h);float s=float(ratio);
    // nearbyint uses round-to-nearest-even, matching Python round for positive ties.
    int rw=std::max(1,int(std::nearbyint(w*ratio))),rh=std::max(1,int(std::nearbyint(h*ratio)));
    return {w,h,size,rw,rh,(size-rw)/2,(size-rh)/2,s};
}
inline std::vector<Detection> decode(const std::vector<float>& out,const Transform& t,float conf,int classes) {
    if(out.size()%6||!std::isfinite(conf)||conf<0||conf>1||classes<1)throw std::invalid_argument("invalid end-to-end output contract");
    std::vector<Detection> result;
    for(size_t i=0;i<out.size();i+=6){
        bool valid=true;for(int j=0;j<6;++j)valid&=std::isfinite(out[i+j]);
        if(!valid)throw std::runtime_error("nonfinite model output");
        if(out[i+4]<conf||out[i+4]>1||out[i+5]<0||out[i+5]>=classes||std::floor(out[i+5])!=out[i+5])continue;
        auto x=[&](float v){return std::clamp((v-t.pad_x)/t.scale,0.f,float(t.width));};
        auto y=[&](float v){return std::clamp((v-t.pad_y)/t.scale,0.f,float(t.height));};
        Detection d{x(out[i]),y(out[i+1]),x(out[i+2]),y(out[i+3]),out[i+4],int(out[i+5])};
        if(d.x2>d.x1&&d.y2>d.y1)result.push_back(d);
    }
    return result;
}
}

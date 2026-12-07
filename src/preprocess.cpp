#include "iv/preprocess.hpp"
#include <opencv2/imgproc.hpp>
namespace iv {
void preprocess_cpu(const cv::Mat& image,const Transform& t,float* out){
    if(image.type()!=CV_8UC3||image.cols!=t.width||image.rows!=t.height)throw std::invalid_argument("expected BGR uint8 image");
    cv::Mat resized;cv::resize(image,resized,{t.resized_w,t.resized_h},0,0,cv::INTER_LINEAR);
    int plane=t.size*t.size;std::fill(out,out+3*plane,114.f/255);
    for(int y=0;y<t.resized_h;++y){const auto* p=resized.ptr<unsigned char>(y);
        for(int x=0;x<t.resized_w;++x)for(int c=0;c<3;++c)
            out[c*plane+(y+t.pad_y)*t.size+x+t.pad_x]=p[3*x+2-c]/255.f;
    }
}
}

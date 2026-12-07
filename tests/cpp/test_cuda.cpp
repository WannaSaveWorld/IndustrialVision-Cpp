#include "iv/preprocess.hpp"
#include <cassert>
#include <iostream>
int main(){
    for(auto shape:std::vector<std::pair<int,int>>{{7,3},{1,1},{641,479},{200,200},{31,1000}}){
        cv::Mat image(shape.second,shape.first,CV_8UC3);cv::randu(image,0,256);
        auto t=iv::transform(image.cols,image.rows,320);std::vector<float> cpu(3*320*320),gpu(cpu.size());
        unsigned char* dimg=nullptr;float* dout=nullptr;cudaStream_t stream{};
        iv::check(cudaStreamCreate(&stream));iv::check(cudaMalloc(&dimg,image.total()*3));iv::check(cudaMalloc(&dout,cpu.size()*4));
        iv::check(cudaMemcpyAsync(dimg,image.data,image.total()*3,cudaMemcpyHostToDevice,stream));
        iv::preprocess_cpu(image,t,cpu.data());iv::preprocess_cuda(dimg,image.cols*3,t,dout,stream);
        iv::check(cudaMemcpyAsync(gpu.data(),dout,gpu.size()*4,cudaMemcpyDeviceToHost,stream));iv::check(cudaStreamSynchronize(stream));
        float maxerr=0;for(size_t i=0;i<cpu.size();++i)maxerr=std::max(maxerr,std::abs(cpu[i]-gpu[i]));
        std::cout<<shape.first<<"x"<<shape.second<<" max_error "<<maxerr<<"\n";assert(maxerr<=1.01f/255);
        cudaFree(dimg);cudaFree(dout);cudaStreamDestroy(stream);
    }
}

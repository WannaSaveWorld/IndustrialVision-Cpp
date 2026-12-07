#pragma once
#include "iv/core.hpp"
#include <opencv2/core.hpp>
#include <cuda_runtime.h>
#include <string>
namespace iv {
inline void check(cudaError_t code){if(code!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(code));}
void preprocess_cpu(const cv::Mat& image,const Transform& t,float* out);
void preprocess_cuda(const unsigned char* bgr,int stride,const Transform& t,float* out,cudaStream_t stream);
}

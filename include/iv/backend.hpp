#pragma once
#include "iv/preprocess.hpp"
#include <memory>
#include <string>
namespace iv {
struct Inference { std::vector<float> output; double host_ms=0,h2d_ms=0,preprocess_ms=0,inference_ms=0,d2h_ms=0; };
class Backend {
public:
    virtual ~Backend()=default;
    virtual void submit(const cv::Mat& image,bool gpu_preprocess)=0;
    virtual Inference collect()=0;
    virtual int size()const=0;
};
class TrtModel;
std::shared_ptr<TrtModel> load_trt(const std::string& path);
std::unique_ptr<Backend> make_trt(std::shared_ptr<TrtModel> model);
std::unique_ptr<Backend> make_ort(const std::string& path,bool cuda);
}

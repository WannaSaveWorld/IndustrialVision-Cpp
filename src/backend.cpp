#include "iv/backend.hpp"
#include <NvInfer.h>
#include <onnxruntime_cxx_api.h>
#include <fstream>
#include <chrono>
#include <iostream>
#include <filesystem>
#include <cstring>
#include <array>

namespace iv {
using Clock=std::chrono::steady_clock;
static double ms(Clock::time_point a,Clock::time_point b){return std::chrono::duration<double,std::milli>(b-a).count();}
class Logger:public nvinfer1::ILogger{
    void log(Severity s,const char* message)noexcept override{if(s<=Severity::kWARNING)std::cerr<<"TensorRT: "<<message<<"\n";}
};
static Logger logger;
template<class T,bool host=false>struct Buffer{
    T* ptr=nullptr;size_t count=0;
    Buffer()=default;Buffer(const Buffer&)=delete;Buffer& operator=(const Buffer&)=delete;
    void resize(size_t n){if(n<=count)return;release();if constexpr(host)check(cudaMallocHost(&ptr,n*sizeof(T)));else check(cudaMalloc(&ptr,n*sizeof(T)));count=n;}
    void release(){if(ptr){if constexpr(host)cudaFreeHost(ptr);else cudaFree(ptr);ptr=nullptr;count=0;}}
    ~Buffer(){release();}
};
struct Stream {cudaStream_t value{};Stream(){check(cudaStreamCreateWithFlags(&value,cudaStreamNonBlocking));}~Stream(){if(value){cudaStreamSynchronize(value);cudaStreamDestroy(value);}}};
struct Event {cudaEvent_t value{};Event(){check(cudaEventCreate(&value));}~Event(){if(value)cudaEventDestroy(value);}};

class TrtModel {
public:
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::string input,output;int image_size=0;size_t output_count=0;
    explicit TrtModel(const std::string& path){
        std::ifstream f(path,std::ios::binary);if(!f)throw std::runtime_error("cannot open engine "+path);
        std::vector<char> bytes((std::istreambuf_iterator<char>(f)),{});
        runtime.reset(nvinfer1::createInferRuntime(logger));if(!runtime)throw std::runtime_error("createInferRuntime failed");
        engine.reset(runtime->deserializeCudaEngine(bytes.data(),bytes.size()));if(!engine)throw std::runtime_error("invalid engine or incompatible TensorRT/GPU");
        if(engine->getNbIOTensors()!=2)throw std::runtime_error("expected one input and one output");
        for(int i=0;i<2;++i){std::string n=engine->getIOTensorName(i);
            if(engine->getTensorDataType(n.c_str())!=nvinfer1::DataType::kFLOAT)throw std::runtime_error("expected float32 I/O even for internal FP16/INT8");
            if(engine->getTensorIOMode(n.c_str())==nvinfer1::TensorIOMode::kINPUT)input=n;else output=n;
        }
        auto in=engine->getTensorShape(input.c_str()),out=engine->getTensorShape(output.c_str());
        if(in.nbDims!=4||in.d[0]!=1||in.d[1]!=3||in.d[2]<=0||in.d[2]!=in.d[3])throw std::runtime_error("expected fixed [1,3,S,S]");
        if(out.nbDims!=3||out.d[0]!=1||out.d[1]<=0||out.d[2]!=6)throw std::runtime_error("expected end-to-end [1,K,6]");
        image_size=in.d[2];output_count=size_t(out.d[1])*6;
    }
};
class TrtSlot final:public Backend{
    std::shared_ptr<TrtModel> model_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;
    Buffer<float> input_,output_;Buffer<unsigned char> bgr_;
    Buffer<float,true> host_input_,host_output_;Buffer<unsigned char,true> host_bgr_;
    // Declared after buffers: destructor explicitly drains stream before any buffers are released.
    Stream stream_;std::array<Event,5> events_;bool busy_=false;double host_ms_=0;
    void record(int i){check(cudaEventRecord(events_[i].value,stream_.value));}
public:
    explicit TrtSlot(std::shared_ptr<TrtModel> model):model_(std::move(model)){
        context_.reset(model_->engine->createExecutionContext());if(!context_)throw std::runtime_error("cannot create context");
        size_t n=3*size_t(size())*size();input_.resize(n);host_input_.resize(n);
        output_.resize(model_->output_count);host_output_.resize(model_->output_count);
        if(!context_->setTensorAddress(model_->input.c_str(),input_.ptr)||!context_->setTensorAddress(model_->output.c_str(),output_.ptr))throw std::runtime_error("binding failed");
    }
    ~TrtSlot()override{cudaStreamSynchronize(stream_.value);}
    int size()const override{return model_->image_size;}
    void submit(const cv::Mat& image,bool gpu)override{
        if(busy_)throw std::logic_error("slot reused before collect");
        auto begin=Clock::now();auto t=transform(image.cols,image.rows,size());
        if(image.type()!=CV_8UC3)throw std::invalid_argument("expected uint8 BGR");
        if(gpu){
            size_t bytes=image.total()*3;host_bgr_.resize(bytes);bgr_.resize(bytes);
            for(int y=0;y<image.rows;++y)std::memcpy(host_bgr_.ptr+y*image.cols*3,image.ptr(y),image.cols*3);
            host_ms_=ms(begin,Clock::now());record(0);
            check(cudaMemcpyAsync(bgr_.ptr,host_bgr_.ptr,bytes,cudaMemcpyHostToDevice,stream_.value));record(1);
            preprocess_cuda(bgr_.ptr,image.cols*3,t,input_.ptr,stream_.value);record(2);
        }else{
            preprocess_cpu(image,t,host_input_.ptr);host_ms_=ms(begin,Clock::now());record(0);
            check(cudaMemcpyAsync(input_.ptr,host_input_.ptr,input_.count*4,cudaMemcpyHostToDevice,stream_.value));record(1);record(2);
        }
        if(!context_->enqueueV3(stream_.value))throw std::runtime_error("enqueueV3 failed");record(3);
        check(cudaMemcpyAsync(host_output_.ptr,output_.ptr,model_->output_count*4,cudaMemcpyDeviceToHost,stream_.value));record(4);busy_=true;
    }
    Inference collect()override{
        if(!busy_)throw std::logic_error("collect before submit");
        check(cudaEventSynchronize(events_[4].value));busy_=false;
        Inference r;r.output.assign(host_output_.ptr,host_output_.ptr+model_->output_count);r.host_ms=host_ms_;
        double* times[]={&r.h2d_ms,&r.preprocess_ms,&r.inference_ms,&r.d2h_ms};
        for(int i=0;i<4;++i){float v;check(cudaEventElapsedTime(&v,events_[i].value,events_[i+1].value));*times[i]=v;}
        return r;
    }
};
class OrtBackend final:public Backend{
    Ort::Env env_{ORT_LOGGING_LEVEL_WARNING,"industrialvision"};Ort::SessionOptions opts_;
    std::unique_ptr<Ort::Session> session_;std::string input_name_,output_name_;
    std::vector<int64_t> input_shape_;std::vector<float> input_;Inference result_;bool busy_=false;int size_=0;
public:
    OrtBackend(const std::string& path,bool cuda){
        opts_.SetIntraOpNumThreads(1);opts_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        if(cuda){OrtCUDAProviderOptionsV2* options=nullptr;auto& api=Ort::GetApi();Ort::ThrowOnError(api.CreateCUDAProviderOptions(&options));
            try {Ort::ThrowOnError(api.SessionOptionsAppendExecutionProvider_CUDA_V2(opts_,options));}catch(...){api.ReleaseCUDAProviderOptions(options);throw;}api.ReleaseCUDAProviderOptions(options);}
        session_=std::make_unique<Ort::Session>(env_,std::filesystem::path(path).c_str(),opts_);
        if(session_->GetInputCount()!=1||session_->GetOutputCount()!=1)throw std::runtime_error("expected one input/output");
        Ort::AllocatorWithDefaultOptions alloc;input_name_=session_->GetInputNameAllocated(0,alloc).get();output_name_=session_->GetOutputNameAllocated(0,alloc).get();
        input_shape_=session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        if(input_shape_.size()!=4||input_shape_[0]!=1||input_shape_[1]!=3||input_shape_[2]<=0||input_shape_[2]!=input_shape_[3])throw std::runtime_error("expected [1,3,S,S]");
        size_=int(input_shape_[2]);input_.resize(3*size_t(size_)*size_);
    }
    int size()const override{return size_;}
    void submit(const cv::Mat& image,bool gpu)override{
        if(gpu)throw std::invalid_argument("ORT reference uses CPU preprocessing; use TensorRT for fused CUDA pipeline");
        if(busy_)throw std::logic_error("collect required");
        result_=Inference{};auto begin=Clock::now();preprocess_cpu(image,transform(image.cols,image.rows,size_),input_.data());result_.preprocess_ms=ms(begin,Clock::now());
        auto mem=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
        auto tensor=Ort::Value::CreateTensor<float>(mem,input_.data(),input_.size(),input_shape_.data(),4);
        const char* ins[]={input_name_.c_str()},*outs[]={output_name_.c_str()};begin=Clock::now();
        auto results=session_->Run(Ort::RunOptions{nullptr},ins,&tensor,1,outs,1);result_.inference_ms=ms(begin,Clock::now());
        auto info=results[0].GetTensorTypeAndShapeInfo();auto shape=info.GetShape();
        if(shape.size()!=3||shape[0]!=1||shape[2]!=6||info.GetElementType()!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)throw std::runtime_error("expected float32 end-to-end [1,K,6]");
        auto* p=results[0].GetTensorData<float>();result_.output.assign(p,p+info.GetElementCount());busy_=true;
    }
    Inference collect()override{if(!busy_)throw std::logic_error("submit required");busy_=false;return std::move(result_);}
};
std::shared_ptr<TrtModel> load_trt(const std::string& path){return std::make_shared<TrtModel>(path);}
std::unique_ptr<Backend> make_trt(std::shared_ptr<TrtModel> model){return std::make_unique<TrtSlot>(std::move(model));}
std::unique_ptr<Backend> make_ort(const std::string& path,bool cuda){return std::make_unique<OrtBackend>(path,cuda);}
}

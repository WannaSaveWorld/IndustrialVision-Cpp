#include "iv/backend.hpp"
#include "iv/queue.hpp"
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <filesystem>
#include <fstream>
#include <thread>
#include <chrono>
#include <iostream>
#include <deque>
#include <map>
#include <atomic>
#include <numeric>

using json=nlohmann::json;
using Clock=std::chrono::steady_clock;
namespace fs=std::filesystem;
double elapsed(Clock::time_point a,Clock::time_point b){return std::chrono::duration<double,std::milli>(b-a).count();}
struct Job{size_t index;fs::path path;cv::Mat image;Clock::time_point begin;};
struct Result{Job job;iv::Inference inference;iv::Transform transform;double latency;};

int run(int argc,char** argv){
    if(argc==2&&std::string(argv[1])=="--help"){
        std::cout<<"IndustrialVision: --model PATH --input IMAGE_OR_FOLDER --output JSONL\n"
                 <<"  --backend trt|ort --mode serial|async --preprocess cpu|cuda\n"
                 <<"  --warmup N --repeat N --conf FLOAT --classes N --summary JSON\n"
                 <<"  --ort-cuda 0|1 --tensor-dir DIRECTORY\n"
                 <<"ORT requires serial/cpu; CUDA provider additionally requires a CUDA-enabled ORT SDK.\n";return 0;
    }
    std::map<std::string,std::string> args;
    for(int i=1;i<argc;i+=2){if(i+1>=argc)throw std::invalid_argument("arguments are --key value pairs");args.emplace(argv[i],argv[i+1]);}
    auto get=[&](std::string key,std::string fallback=""){auto it=args.find(key);return it==args.end()?fallback:it->second;};
    for(const auto& p:args)if(p.first!="--model"&&p.first!="--input"&&p.first!="--output"&&p.first!="--summary"&&p.first!="--backend"&&p.first!="--mode"&&p.first!="--preprocess"&&p.first!="--repeat"&&p.first!="--warmup"&&p.first!="--conf"&&p.first!="--classes"&&p.first!="--tensor-dir"&&p.first!="--ort-cuda")throw std::invalid_argument("unknown argument "+p.first);
    auto model=get("--model"),input=get("--input"),output=get("--output","artifacts/predictions.jsonl");
    if(model.empty()||input.empty())throw std::invalid_argument("required: --model path --input image_or_directory");
    std::string backend=get("--backend","trt"),mode=get("--mode","serial"),prep=get("--preprocess","cuda");
    if((backend!="trt"&&backend!="ort")||(mode!="serial"&&mode!="async")||(prep!="cpu"&&prep!="cuda"))throw std::invalid_argument("invalid backend, mode or preprocess");
    if(backend=="ort"&&(mode!="serial"||prep!="cpu"))throw std::invalid_argument("ORT reference requires --mode serial --preprocess cpu");
    int repeat=std::stoi(get("--repeat","1")),warmup=std::stoi(get("--warmup","10")),classes=std::stoi(get("--classes","6"));
    float conf=std::stof(get("--conf","0.001"));
    if(repeat<1||warmup<0||classes<1||!std::isfinite(conf)||conf<0||conf>1)throw std::invalid_argument("invalid numeric argument");
    std::vector<fs::path> files;
    if(fs::is_directory(input)){
        for(const auto& f:fs::directory_iterator(input)){
            auto ext=f.path().extension().string();std::transform(ext.begin(),ext.end(),ext.begin(),[](unsigned char c){return char(std::tolower(c));});
            if(f.is_regular_file()&&(ext==".jpg"||ext==".png"||ext==".bmp"||ext==".jpeg"))files.push_back(f.path());
        }std::sort(files.begin(),files.end());
    }else if(fs::is_regular_file(input))files.push_back(input);
    if(files.empty())throw std::invalid_argument("no input images");
    fs::path outpath(output);if(outpath.has_parent_path())fs::create_directories(outpath.parent_path());
    auto tensors=get("--tensor-dir");if(!tensors.empty())fs::create_directories(tensors);
    int slots=mode=="async"?2:1;
    std::vector<std::unique_ptr<iv::Backend>> runners;
    auto trt=backend=="trt"?iv::load_trt(model):nullptr;
    for(int i=0;i<slots;++i)runners.push_back(backend=="trt"?iv::make_trt(trt):iv::make_ort(model,get("--ort-cuda","0")=="1"));
    auto sample=cv::imread(files.front().string());if(sample.empty())throw std::runtime_error("corrupt warmup image");
    for(int i=0;i<warmup;++i)for(auto& runner:runners){runner->submit(sample,prep=="cuda");runner->collect();}
    iv::BoundedQueue<Job> incoming(4);iv::BoundedQueue<Result> outgoing(4);
    std::exception_ptr failure;std::mutex failure_mutex;
    auto fail=[&]{std::lock_guard<std::mutex> lock(failure_mutex);if(!failure)failure=std::current_exception();incoming.close();outgoing.close();};
    std::vector<double> latencies,service,infer,preprocess,h2d,d2h;size_t written=0;
    auto start=Clock::now();
    std::thread reader([&]{try{size_t n=0;for(int rep=0;rep<repeat;++rep)for(const auto& path:files){
        auto begin=Clock::now();auto image=cv::imread(path.string());if(image.empty())throw std::runtime_error("corrupt image "+path.string());
        if(!incoming.push(Job{n++,path,std::move(image),begin}))return;
    }incoming.close();}catch(...){fail();}});
    std::thread writer([&]{try{
        std::ofstream out(outpath);if(!out)throw std::runtime_error("cannot write results");
        Result result;while(outgoing.pop(result)){
            auto pp=Clock::now();result.latency=elapsed(result.job.begin,pp);auto detections=iv::decode(result.inference.output,result.transform,conf,classes);
            json boxes=json::array();for(const auto& d:detections)boxes.push_back({d.x1,d.y1,d.x2,d.y2,d.score,d.label});
            double post=elapsed(pp,Clock::now());auto& r=result.inference;
            json row={{"index",result.job.index},{"id",result.job.path.stem().string()},{"width",result.transform.width},{"height",result.transform.height},{"detections",boxes},
                {"timing_ms",{{"read_queue_compute",result.latency},{"host_setup",r.host_ms},{"preprocess",r.preprocess_ms},{"h2d",r.h2d_ms},{"inference",r.inference_ms},{"d2h",r.d2h_ms},{"postprocess",post}}}};
            out<<row.dump()<<'\n';if(!out)throw std::runtime_error("result write failed");
            if(!tensors.empty()){
                fs::path rawpath=fs::path(tensors)/(std::to_string(result.job.index)+".bin");std::ofstream f(rawpath,std::ios::binary);
                f.write(reinterpret_cast<const char*>(r.output.data()),r.output.size()*sizeof(float));if(!f)throw std::runtime_error("tensor write failed");
            }
            latencies.push_back(result.latency+post);service.push_back(r.host_ms+r.preprocess_ms+r.h2d_ms+r.inference_ms+r.d2h_ms+post);
            infer.push_back(r.inference_ms);preprocess.push_back(r.preprocess_ms+r.host_ms);h2d.push_back(r.h2d_ms);d2h.push_back(r.d2h_ms);++written;
        }
    }catch(...){fail();}});
    struct Pending{int slot;Job job;};std::deque<Pending> pending;
    auto collect=[&]{auto item=std::move(pending.front());pending.pop_front();auto result=runners[item.slot]->collect();
        auto t=iv::transform(item.job.image.cols,item.job.image.rows,runners[item.slot]->size());double latency=elapsed(item.job.begin,Clock::now());
        item.job.image.release();return outgoing.push(Result{std::move(item.job),std::move(result),t,latency});};
    try{
        Job job;int next=0;while(incoming.pop(job)){
            if(pending.size()==size_t(slots)&&!collect())break;
            runners[next]->submit(job.image,prep=="cuda");pending.push_back({next,std::move(job)});next=(next+1)%slots;
        }
        while(!pending.empty())if(!collect())break;
        outgoing.close();
    }catch(...){fail();}
    incoming.close();reader.join();outgoing.close();writer.join();
    if(failure)std::rethrow_exception(failure);
    double total=elapsed(start,Clock::now());
    if(written!=files.size()*size_t(repeat))throw std::runtime_error("pipeline did not drain all inputs");
    auto stats=[](std::vector<double> xs){std::sort(xs.begin(),xs.end());auto p=[&](double q){return xs[std::min(xs.size()-1,size_t(q*(xs.size()-1)))];};return json{{"mean",std::accumulate(xs.begin(),xs.end(),0.)/xs.size()},{"p50",p(.5)},{"p95",p(.95)}};};
    json summary={{"backend",backend},{"ort_cuda",get("--ort-cuda","0")=="1"},{"model",model},{"mode",mode},{"preprocess",prep},{"frames",written},{"warmup_per_slot",warmup},{"wall_ms",total},{"throughput_fps",written*1000./total},
        {"latency_including_read_and_queue_ms",stats(latencies)},{"service_without_queue_ms",stats(service)},{"inference_ms",stats(infer)},{"preprocess_and_host_setup_ms",stats(preprocess)},{"h2d_ms",stats(h2d)},{"d2h_ms",stats(d2h)},
        {"timing_scope","wall includes image reading, bounded queues, processing, JSONL and optional tensor writes; CUDA stages use events; ORT inference includes its transfers"}};
    fs::path sp=get("--summary",output+".summary.json");if(sp.has_parent_path())fs::create_directories(sp.parent_path());std::ofstream sf(sp);sf<<summary.dump(2);if(!sf)throw std::runtime_error("cannot write summary");
    std::cout<<summary.dump(2)<<'\n';return 0;
}
int main(int argc,char** argv){try{return run(argc,argv);}catch(const std::exception& e){std::cerr<<"Error: "<<e.what()<<'\n';return 1;}}

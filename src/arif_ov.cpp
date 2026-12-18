// CORTEX v47 ve karar başlığı tek OpenVINO grafiğinde çalışır.
#include <openvino/openvino.hpp>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
struct Arif {
    ov::Core core;
    ov::CompiledModel model;
    ov::InferRequest req;
    Arif(const char *path, int threads) {
        ov::AnyMap props{ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY),
                         ov::hint::inference_precision(ov::element::f32),ov::num_streams(1)};
        if(threads>0)props.insert(ov::inference_num_threads(threads));
        // OpenVINO 2026.5.1 tek iş parçacığında bu grafiği Snippets ile derlerken çöküyor.
        if(threads==1 || (threads==0 && std::thread::hardware_concurrency()==1))
            props["SNIPPETS_MODE"]=std::string("DISABLE");
        if (auto dir=std::getenv("ARIF_CACHE_DIR"); dir && *dir)
            props.insert(ov::cache_dir(dir));
        model=core.compile_model(std::string(path),"CPU",props);
        if (model.get_property(ov::model_name)!="ARIF_CORTEX_v47" ||
            model.inputs().size()!=4 || model.outputs().size()!=1 ||
            model.output(0).get_element_type()!=ov::element::f32)
            throw std::runtime_error("ARIF CORTEX v47 grafiği bekleniyor");
        for(auto name: {"input_ids","attention_mask","readout_locs","clause_indices"})
            if(model.input(name).get_element_type()!=ov::element::i64)
                throw std::runtime_error("Girdi biçimi geçersiz");
        req=model.create_infer_request();
    }
    void feed(const char* name, size_t rows, size_t cols, const int64_t *values) {
        ov::Tensor t(ov::element::i64,{rows,cols});
        if (values) std::copy_n(values,rows*cols,t.data<int64_t>());
        else std::fill_n(t.data<int64_t>(),rows*cols,1);
        req.set_tensor(name,t);
    }
};
}
extern "C" void *arif_ov_open(const char *path,int threads,char *err,size_t cap) noexcept {
    try { return new Arif(path,threads); }
    catch(const std::exception& e) {std::snprintf(err,cap,"%s",e.what());}
    catch(...) {std::snprintf(err,cap,"OpenVINO");}
    return nullptr;
}
extern "C" void arif_ov_close(void *ptr) noexcept {delete static_cast<Arif*>(ptr);}
extern "C" int arif_ov_run(void *ptr,const int64_t *ids,size_t n,const int64_t *locs,size_t r,
                            const int64_t *ix,size_t m,size_t k,float *out,char *err,size_t cap) noexcept {
    try {
        auto &a=*static_cast<Arif*>(ptr);
        a.feed("input_ids",1,n,ids);
        a.feed("attention_mask",1,n,nullptr);
        a.feed("readout_locs",1,r,locs);
        a.feed("clause_indices",m,k,ix);
        a.req.infer();
        auto y=a.req.get_output_tensor(0);
        if(y.get_shape()!=ov::Shape{1,r,255}||!y.is_continuous())
            throw std::runtime_error("Karar boyutu geçersiz");
        std::copy_n(y.data<const float>(),r*255,out);
        return 0;
    } catch(const std::exception& e) {std::snprintf(err,cap,"%s",e.what());}
    catch(...) {std::snprintf(err,cap,"OpenVINO");}
    return -1;
}

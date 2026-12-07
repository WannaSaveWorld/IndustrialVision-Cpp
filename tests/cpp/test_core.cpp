#include "iv/core.hpp"
#include "iv/queue.hpp"
#include <cassert>
#include <future>
#include <chrono>

int main() {
    using namespace iv;
    auto t = transform(200,100,400);
    assert(t.pad_y==100 && t.scale==2.f);
    auto ds=decode({20,120,100,180,.8f,2},t,.25f,6);
    assert(ds.size()==1 && ds[0].x1==10 && ds[0].y1==10 && ds[0].x2==50 && ds[0].y2==40);
    assert(decode({0,0,1,1,.1f,0},t,.25f,6).empty());
    bool nonfinite=false;
    try { decode({0,0,1,1,NAN,0},t,.25f,6); } catch(const std::exception&) { nonfinite=true; }
    assert(nonfinite);
    bool invalid=false;
    try { transform(0,2,320); } catch(const std::exception&) { invalid=true; }
    assert(invalid);
    BoundedQueue<int> q(1);
    assert(q.push(7));
    auto producer=std::async(std::launch::async,[&]{return q.push(8);});
    assert(producer.wait_for(std::chrono::milliseconds(20))==std::future_status::timeout);
    q.close();
    assert(!producer.get());
    int x;assert(q.pop(x)&&x==7);assert(!q.pop(x));
    BoundedQueue<int> empty(1);
    auto consumer=std::async(std::launch::async,[&]{int y;return empty.pop(y);});
    empty.close();assert(!consumer.get());
    return 0;
}

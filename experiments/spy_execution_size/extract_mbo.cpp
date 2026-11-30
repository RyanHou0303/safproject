// Extract best-quote events in stream order with summed shares per F_LAST group.
// Input is one decompressed DBN v1 XNAS.ITCH file on stdin. Prices use $1e-9.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using Ns = int64_t;
using Totals = std::array<int64_t, 6>;
constexpr Ns SECOND = 1'000'000'000;
constexpr int64_t UNDEF_PX = INT64_MAX;
const std::array<const char*,6> STREAMS = {
    "bid_add","ask_add","bid_execution","ask_execution","bid_cancel","ask_cancel"
};
void require(bool ok, const char* desc) { if (!ok) throw std::runtime_error(desc); }
struct Record {
    uint8_t length, rtype; uint16_t publisher; uint32_t instrument; uint64_t ts_event;
    uint64_t order_id; int64_t price; uint32_t size;
    uint8_t flags, channel; char action, side; int64_t ts_recv; int32_t ts_in_delta; uint32_t sequence;
};
static_assert(sizeof(Record)==56 && offsetof(Record,ts_recv)==40 && offsetof(Record,action)==38);
struct Order { int64_t price, size; char side; };
struct Quote {
    int64_t bid=0, bs=0, ask=0, as=0;
    bool valid() const { return bid>0 && ask>bid && ask<UNDEF_PX && bs>0 && as>0; }
    int64_t mid2() const { return valid() ? bid+ask : -1; }
};
struct Book {
    std::unordered_map<uint64_t,Order> orders;
    std::map<int64_t,int64_t> bids, asks;
    void level(char side,int64_t price,int64_t delta) {
        require(side=='B'||side=='A', "unknown resting side");
        auto& levels=side=='B'?bids:asks;
        auto it=levels.try_emplace(price,0).first;
        it->second+=delta; require(it->second>=0,"negative quantity at price level");
        if (!it->second) levels.erase(it);
    }
    void apply(const Record& r) {
        switch (r.action) {
        case 'R': orders.clear(); bids.clear(); asks.clear(); break;
        case 'A': {
            require(orders.emplace(r.order_id,Order{r.price,r.size,r.side}).second,"duplicate active order id");
            level(r.side,r.price,r.size); break;
        }
        case 'M':
        case 'C': {
            auto it=orders.find(r.order_id); require(it!=orders.end(),"update for unknown resting order");
            Order& o=it->second;
            if (r.action=='M') {
                level(o.side,o.price,-o.size);
                o={r.price,r.size,r.side};
                level(o.side,o.price,o.size);
            } else {
                require(r.size<=o.size,"oversized reduction");
                level(o.side,o.price,-int64_t(r.size));
                o.size-=r.size;
                if (!o.size) orders.erase(it);
            }
            break;
        }
        case 'F': case 'T': case 'N': break;
        default: throw std::runtime_error("unknown action in book");
        }
    }
    Quote best() const {
        if (bids.empty()||asks.empty()) return {};
        const auto bid=bids.rbegin();
        return {bid->first,bid->second,asks.begin()->first,asks.begin()->second};
    }
};

struct EventRow { Ns time, size; int64_t dim; };
struct Replay {
    const Ns start,end;
    Book book;
    Quote before;
    std::vector<Record> group;
    std::vector<std::array<Ns,2>> intervals;
    std::ofstream output;
    std::array<EventRow,8> merged{};
    std::array<int,8> order{};
    Totals all{};
    int used=0;
    int64_t raw=0,groups=0,eligible_groups=0,first_ts=-1,last_ts=-1,run_start=-1;
    uint16_t publisher=0; uint32_t instrument=0; uint8_t channel=0;
    Replay(Ns s,Ns e,const std::string& path):start(s),end(e),output(path,std::ios::binary) {
        require(output.good(),"cannot open event output");
    }
    void close_run(Ns t) {
        const Ns left=std::max(start,run_start),right=std::min(end,t);
        if (left<right) {
            if (!intervals.empty() && intervals.back()[1]==left) intervals.back()[1]=right;
            else intervals.push_back({left,right});
        }
        run_start=-1;
    }
    void consume(const Record& r) {
        require(r.rtype==160 && r.length==14,"unexpected DBN record schema");
        if (!raw) {publisher=r.publisher;instrument=r.instrument;channel=r.channel;}
        require(r.publisher==publisher && r.instrument==instrument && r.channel==channel,"mixed sources");
        const bool warm_clear=r.action=='R' && r.ts_recv<start;
        require((r.flags&32)||(!(r.flags&4)&&(!(r.flags&8)||warm_clear)),"bad incremental book/time flags");
        ++raw; group.push_back(r); book.apply(r);
        if (!(r.flags&128)) return;
        const Ns t=r.ts_recv;
        if (first_ts<0) first_ts=t;
        require(t>=last_ts, "group clock regressed");
        const bool snapshot=group.front().flags&32;
        bool reset=false;
        for (const auto& item:group) {
            require(bool(item.flags&32)==snapshot,"mixed snapshot and incremental group");
            reset|=item.action=='R';
        }
        const bool eligible=!snapshot && !reset && before.valid();
        if (eligible && t>=start && t<end) ++eligible_groups;
        if (!snapshot && !reset) classify(eligible,t);
        for (int i=0;i<used;++i) {
            auto& event=merged[order[i]];
            output.write(reinterpret_cast<const char*>(&event),sizeof(event));
            event={};
        }
        used=0;
        before=book.best();
        if (run_start>=0 && !before.valid()) close_run(t);
        else if (run_start<0 && before.valid()) run_start=t;
        last_ts=t; ++groups; group.clear();
    }
    void arrival(int kind,const Record& r,bool eligible,Ns group_ts) {
        require((r.side=='B'||r.side=='A')&&r.size>0&&r.price!=UNDEF_PX,"invalid classified event");
        require(last_ts<=r.ts_recv && r.ts_recv<=group_ts,"arrival outside completed group");
        if (!eligible || r.ts_recv<start || r.ts_recv>=end) return;
        const bool bid=r.side=='B';
        const int basic=kind+(bid?0:1);
        ++all[basic];
        const int64_t top=bid?before.bid:before.ask;
        int dim=basic;
        if (r.price!=top) {
            if (kind==0 && (bid ? r.price>top : r.price<top)) dim=6+(bid?0:1);
            else return;
        }
        auto& event=merged[dim];
        if (event.size==0) {
            order[used++]=dim;
            event.time=r.ts_recv;
            event.dim=dim;
        }
        event.size+=r.size;
    }
    void classify(bool eligible,Ns t) {
        for (size_t i=0;i<group.size();) {
            size_t j=i+1;
            while (j<group.size() && group[j].sequence==group[i].sequence) ++j;
            const size_t n=j-i; const Record& r=group[i];
            if (n==1 && r.action=='A') arrival(0,r,eligible,t);
            else if (n==1 && r.action=='C') arrival(4,r,eligible,t);
            else if ((n==3&&r.action=='T'&&group[i+1].action=='F'&&group[i+2].action=='C') ||
                     (n==2&&r.action=='F'&&group[i+1].action=='C')) {
                const auto& f=group[j-2];const auto& c=group[j-1];
                require(f.order_id==c.order_id&&f.side==c.side&&f.size==c.size,"unmatched fill/cancel");
                arrival(2,f,eligible,t);
            } else if (n==2&&r.action=='C'&&group[i+1].action=='A') {
                arrival(4,r,eligible,t); arrival(0,group[i+1],eligible,t);
            } else require(n==1 && (r.action=='T'||r.action=='N'||r.action=='R'),"unrecognized source sequence");
            i=j;
        }
    }
    void finish(const std::string& audit_path) {
        require(first_ts<=start && last_ts>=end,"incomplete input session");
        if (run_start>=0) close_run(end);
        output.close(); require(output.good(),"event write failed");
        std::ofstream audit(audit_path);
        audit<<"{\"raw_including_warmup\":"<<raw<<",\"completed_groups\":"<<groups<<",\"eligible_groups\":"<<eligible_groups<<",\"all_stream_counts\":[";
        for (unsigned i=0;i<all.size();++i) {if (i) audit<<','; audit<<all[i];}
        audit<<"],\"intervals_ns\":[";
        for (unsigned i=0;i<intervals.size();++i) {
            if (i) audit<<',';
            audit<<'['<<intervals[i][0]<<','<<intervals[i][1]<<']';
        }
        audit<<"]}"; audit.close(); require(audit.good(),"audit write failed");
    }
};
int main(int argc,char** argv) {
    try {
        require(argc==5, "usage: replay START_NS END_NS EVENTS_BIN AUDIT_JSON < decompressed.dbn");
        const Ns s=std::stoll(argv[1]),e=std::stoll(argv[2]);
        require(s>=0&&e>s&&(e-s)%SECOND==0,"invalid sample window");
        uint8_t pre[8]; require(fread(pre,1,8,stdin)==8&&!memcmp(pre,"DBN\1",4),"expected DBN v1");
        uint32_t m; memcpy(&m,pre+4,4);require(m>=18&&m<1024*1024,"invalid DBN metadata");
        std::vector<char> meta(m);require(fread(meta.data(),1,m,stdin)==m,"truncated DBN metadata");
        require(!memcmp(meta.data(),"XNAS.ITCH\0",10),"unexpected DBN dataset");
        Replay job(s,e,argv[3]);
        std::array<Record,4096> chunk;
        while (true) {
            size_t bytes=fread(chunk.data(),1,sizeof(chunk),stdin);
            if (!bytes) break;
            require(bytes%sizeof(Record)==0,"truncated MBO record");
            for (size_t i=0;i<bytes/sizeof(Record)&&job.last_ts<e;++i) job.consume(chunk[i]);
        }
        require(!ferror(stdin),"input stream failed");
        job.finish(argv[4]); return 0;
    } catch(const std::exception& err) { std::cerr<<err.what()<<"\n"; return 1; }
}

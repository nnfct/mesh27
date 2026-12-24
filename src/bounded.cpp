// Maximise 2-round distinct cross-role packets with a per-directed-edge budget.
// Each recipient keeps first-round packets. No source may be counted twice.
// Enumerate small shell subsets once per recipient then use bit extraction.
#include <array>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <fstream>
#include <cassert>
#include <vector>
#ifdef __BMI2__
#include <immintrin.h>
#endif
using namespace std;
using bits = uint32_t;
constexpr int N=27,U=13;
inline int compact(bits n, bits mask){
#ifdef __BMI2__
    return _pext_u32(n,mask);
#else
    int x=0,k=0;
    for(;mask;mask&=mask-1) x|=!!(n&(mask&-mask))<<k++;
    return x;
#endif
}
bits adj[N], shell[N];
unsigned char table[N][4096];
bool match(int b,bits neighbors, int* mate, bits &seen) {
    for(bits a=neighbors&adj[b];a;a&=a-1) {
        int r=__builtin_ctz(a);
        if(seen>>r&1) continue;
        seen|=1u<<r;
        if(mate[r]<0||match(mate[r],neighbors,mate,seen)){mate[r]=b;return true;}
    }
    return false;
}
int main(){
    for(int i=0;i<N;++i)for(int j=0;j<N;++j){
        int d=abs(i%3-j%3)+abs(i/3%3-j/3%3)+abs(i/9-j/9);
        if(d==1)adj[i]|=1u<<j;
        if(d==2)shell[i]|=1u<<j;
    }
    for(int i=0;i<N;i++){
        assert(__builtin_popcount(shell[i])<=12);
        for(bits b=shell[i];b;b=(b-1)&shell[i]){
            int k=0,mate[N];fill_n(mate,N,-1);
            for(bits r=b;r;r&=r-1){
                bits seen=0;k+=match(__builtin_ctz(r),adj[i],mate,seen);
            }
            table[i][compact(b,shell[i])]=k;
        }
    }
    int best=-1,best_first=-1,ties=0,mask=0,full=0;
    long long hist[183]={},total=0;
    for(bits b=(1u<<U)-1;b<(1u<<N);){
        int first=0,extra=0;
        for(bits r=b;r;r&=r-1){
            int i=__builtin_ctz(r);
            first+=__builtin_popcount(adj[i]&~b);
            extra+=table[i][compact(~b,shell[i])];
        }
        int v=first+extra;++hist[v];++total;
        if(v>best){best=v;best_first=-1;ties=0;}
        if(v==best){
            ++ties;
            if(first>best_first){
                best_first=first;mask=b;full=0;
                for(bits r=b;r;r&=r-1){
                    int i=__builtin_ctz(r);full+=__builtin_popcount((adj[i]|shell[i])&~b);
                }
            }
        }
        bits c=b&-b,t=b+c;
        b=(((t^b)>>2)/c)|t;
    }
    assert(total==20058300);
    cout<<"assignments,best,ties,mask,first,uncapped\n"<<total<<","<<best<<","<<ties<<","<<mask<<","<<best_first<<","<<full<<"\n";
    ofstream f("results/bounded_hist.csv");
    f<<"pairs,assignments\n";
    for(int x=0;x<=182;++x) if(hist[x]) f<<x<<","<<hist[x]<<"\n";
}

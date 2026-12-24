// Enumerate every labelled 13/14 assignment; no quotient by rotations.
#include <array>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <fstream>
#include <vector>
#include <cassert>
using namespace std;
int main(int argc, char** argv){
    const int X=argc>1?atoi(argv[1]):3, Y=argc>2?atoi(argv[2]):3, Z=argc>3?atoi(argv[3]):3;
    constexpr int N=27, U=13, B=1<<N, H=5, P=U*(N-U);
    assert(X*Y*Z==N);
    uint32_t ball[N][H]={};
    for(int i=0;i<N;++i)for(int j=0;j<N;++j){
        int d=abs(i%X-j%X)+abs(i/X%Y-j/X%Y)+abs(i/(X*Y)-j/(X*Y));
        for(int h=0;h<H;h++)if(d<=h+1)ball[i][h]|=1u<<j;
    }
    long long hist[H][P+1]={},joint[P+1][P+1]={};
    int top1[H]={},tieopt[H]={};
    int opt[H]={},worst[H]={}, bestVal[H]={}, minVal[H]={}, ties[H]={};
    fill_n(minVal,H,P+1);
    uint32_t b=(1u<<U)-1;
    long long count=0;
    vector<int> winners;
    while(b<B){
        int val[H]={};
        for(uint32_t r=b;r;r&=r-1){
            int i=__builtin_ctz(r);
            for(int h=0;h<H;++h)val[h]+=__builtin_popcount(ball[i][h]&~b);
        }
        for(int h=0;h<H;h++){
            int x=val[h]; ++hist[h][x];
            if(x>bestVal[h]){bestVal[h]=x;opt[h]=b;ties[h]=0;top1[h]=-1;}
            if(x==bestVal[h]){ ++ties[h]; if(val[0]>top1[h]){top1[h]=val[0];tieopt[h]=b;} }
            if(x<minVal[h]){minVal[h]=x;worst[h]=b;}
        }
        if(val[1]==bestVal[1]){ if(ties[1]==1) winners.clear(); winners.push_back(b); }
        ++joint[val[0]][val[1]]; ++count;
        uint32_t c=b&-b, t=b+c;
        b=(((t^b)>>2)/c)|t;
    }
    assert(count==20058300);
    string name=to_string(X)+"x"+to_string(Y)+"x"+to_string(Z);
    ofstream z("results/optimal2_"+name+".csv");z<<"mask\n";for(auto r:winners) z<<r<<"\n";
    ofstream f("results/frontier_"+name+".csv"),g("results/hist_"+name+".csv");
    f<<"one,two,assignments\n";g<<"radius,cross_pairs,assignments\n";
    for(int i=0;i<=P;++i)for(int j=0;j<=P;++j)
        if(joint[i][j])f<<i<<","<<j<<","<<joint[i][j]<<"\n";
    cout<<"shape,radius,minimum,mean,maximum,n_max,max_mask,min_mask,max_tiebreak_first\n";
    for(int h=0;h<H;++h){
        long long sum=0;
        for(int i=0;i<=P;i++)if(hist[h][i]){
            g<<h+1<<","<<i<<","<<hist[h][i]<<"\n";sum+=i*hist[h][i];
        }
        cout<<name<<","<<h+1<<","<<minVal[h]<<","<<double(sum)/count<<","<<bestVal[h]<<","<<ties[h]<<","<<opt[h]<<","<<worst[h]<<","<<tieopt[h]<<"\n";
    }
}

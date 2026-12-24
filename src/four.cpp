// Find the smallest-mask representative for each supported score pair.
#include <iostream>
#include <cstdint>
#include <algorithm>
#include <cstdlib>
using namespace std;
int main(){
    uint32_t first[27]={},second[27]={};
    for(int i=0;i<27;++i)for(int j=0;j<27;++j){
        int d=abs(i%3-j%3)+abs(i/3%3-j/3%3)+abs(i/9-j/9);
        if(d==1)first[i]|=1u<<j;
        if(d==2)second[i]|=1u<<j;
    }
    int goals[4][2]={{54,54},{45,78},{42,85},{36,93}}, rep[4]={};
    for(uint32_t b=(1u<<13)-1;b<(1u<<27);){
        int x=0,y=0;
        for(uint32_t r=b;r;r&=r-1){
            int i=__builtin_ctz(r);
            x+=__builtin_popcount(first[i]&~b);
            y+=__builtin_popcount(second[i]&~b);
        }
        for(int v=0;v<4;v++)if(x==goals[v][0]&&x+y==goals[v][1]&&!rep[v])rep[v]=b;
        uint32_t c=b&-b,t=b+c;
        b=(((t^b)>>2)/c)|t;
    }
    for(int i:rep)cout<<i<<' ';
}

// Exact active X weight12 logical word enumeration and all wt6 ambiguity groups.
// Assumes 35 independent X-centralizer rows: 19 X stabilizers +16 logical.
#include <cstdint>
#include <vector>
#include <array>
#include <algorithm>
#include <iostream>
#include <cassert>
#include <omp.h>
int main(){
 std::array<uint64_t,35> r;for(auto &v:r)std::cin>>v;
 std::vector<uint64_t> low(1u<<17),high(1u<<18);
 for(unsigned i=1;i<low.size();i++)low[i]=low[i&(i-1)]^r[__builtin_ctz(i)];
 for(unsigned i=1;i<high.size();i++)high[i]=high[i&(i-1)]^r[17+__builtin_ctz(i)];
 std::vector<uint64_t> words;
 #pragma omp parallel
 {
  std::vector<uint64_t> local;
  #pragma omp for schedule(dynamic,32)
  for(unsigned h=4;h<high.size();h++){
   for(auto a:low){uint64_t w=a^high[h];if(__builtin_popcountll(w)==12)local.push_back(w);}
  }
  #pragma omp critical
  words.insert(words.end(),local.begin(),local.end());
 }
 std::sort(words.begin(),words.end());assert(words.size()==24570);
 std::vector<uint64_t> err;err.reserve(words.size()*924);
 for(auto w:words){
  unsigned p[12],m=0;uint64_t v=w;while(v){p[m++]=__builtin_ctzll(v);v&=v-1;}assert(m==12);
  for(unsigned a=0;a<7;a++)for(unsigned b=a+1;b<8;b++)for(unsigned c=b+1;c<9;c++)for(unsigned d=c+1;d<10;d++)for(unsigned e=d+1;e<11;e++)for(unsigned f=e+1;f<12;f++)err.push_back((1ULL<<p[a])|(1ULL<<p[b])|(1ULL<<p[c])|(1ULL<<p[d])|(1ULL<<p[e])|(1ULL<<p[f]));
 }
 assert(err.size()==words.size()*924);
 std::sort(err.begin(),err.end());err.erase(std::unique(err.begin(),err.end()),err.end());
 std::array<uint32_t,63> sig;for(auto &v:sig)std::cin>>v;
 std::vector<uint32_t> sy(err.size());
 #pragma omp parallel for schedule(static)
 for(size_t i=0;i<err.size();i++){uint64_t v=err[i];uint32_t s=0;while(v){unsigned q=__builtin_ctzll(v);v&=v-1;s^=sig[q];}sy[i]=s;}
 std::sort(sy.begin(),sy.end());std::array<uint64_t,64> hist{};uint64_t groups=0,pairs=0;
 for(size_t i=0;i<sy.size();){size_t j=i+1;while(j<sy.size()&&sy[j]==sy[i])j++;unsigned n=j-i;assert(n>=2&&n<=10);hist[n]++;groups++;pairs+=uint64_t(n)*(n-1)/2;i=j;}
 assert(pairs==words.size()*462);
 std::cout<<"WORDS "<<words.size()<<" UNIQUE_ERRORS "<<err.size()<<" GROUPS "<<groups<<" FAIL "<<err.size()-groups<<" PAIRS "<<pairs<<"\n";
 for(unsigned i=0;i<hist.size();i++)if(hist[i])std::cout<<i<<" "<<hist[i]<<"\n";
 std::cout<<"WITNESS "<<words[0]<<"\n";
}

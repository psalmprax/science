// Exhaustive active nontrivial logical words through weight16.
#include <cstdint>
#include <vector>
#include <array>
#include <algorithm>
#include <iostream>
#include <cassert>
int main(){
 std::array<uint64_t,35> r;for(auto &v:r)if(!(std::cin>>v))return 1;
 std::vector<uint64_t> low(1u<<17),high(1u<<18);
 for(unsigned i=1;i<low.size();i++)low[i]=low[i&(i-1)]^r[__builtin_ctz(i)];
 for(unsigned i=1;i<high.size();i++)high[i]=high[i&(i-1)]^r[17+__builtin_ctz(i)];
 std::vector<uint64_t> words;
 #pragma omp parallel
 {
  std::vector<uint64_t> local;
  #pragma omp for schedule(dynamic,32)
  for(unsigned h=4;h<high.size();h++)for(auto a:low){uint64_t w=a^high[h];unsigned d=__builtin_popcountll(w);if(d<=16)local.push_back(w);}
  #pragma omp critical
  words.insert(words.end(),local.begin(),local.end());
 }
 std::sort(words.begin(),words.end());uint64_t n12=0,n14=0,n16=0;for(auto w:words){auto d=__builtin_popcountll(w);assert(d==12||d==14||d==16);if(d==12)n12++;else if(d==14)n14++;else n16++;}
 assert(n12==24570&&n14==277200&&n16==2687076);
 std::cout<<words.size()<<"\n";for(auto w:words)std::cout<<w<<"\n";
}

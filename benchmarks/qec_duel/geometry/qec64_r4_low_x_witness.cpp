// Full 31-row centralizer split enumeration; bounded list of all d<=10 logical masks.
#include <cstdint>
#include <array>
#include <iostream>
#include <vector>
int main(){
 std::array<uint64_t,31> r;for(auto &x:r)if(!(std::cin>>x))return 1;
 std::vector<uint64_t> low(1u<<15),high(1u<<16);
 for(unsigned i=1;i<low.size();i++)low[i]=low[i&(i-1)]^r[__builtin_ctz(i)];
 for(unsigned i=1;i<high.size();i++)high[i]=high[i&(i-1)]^r[15+__builtin_ctz(i)];
 unsigned count=0;
 for(unsigned h=0;h<high.size();h++){
  unsigned logical=h>>4;if(!logical)continue;
  for(uint64_t a:low){uint64_t w=a^high[h];unsigned d=__builtin_popcountll(w);
   if(d<=10){if(++count>1024)return 2;std::cout<<d<<" "<<w<<" "<<logical<<"\n";}
  }
 }
}

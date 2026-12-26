// Independent split-table enumeration of physical X-centralizer words.
// 19 stabilizer basis rows followed by 12 paired logical X rows.
#include <cstdint>
#include <array>
#include <iostream>
#include <vector>
int main(){
 std::array<uint64_t,31> r;for(auto &x:r)if(!(std::cin>>x))return 1;
 std::vector<uint64_t> low(1u<<15),high(1u<<16);
 for(unsigned i=1;i<low.size();i++)low[i]=low[i&(i-1)]^r[__builtin_ctz(i)];
 for(unsigned i=1;i<high.size();i++)high[i]=high[i&(i-1)]^r[15+__builtin_ctz(i)];
 std::array<uint64_t,15> count{},witness{},character{};
 for(unsigned h=0;h<high.size();h++){
  unsigned logical=h>>4;if(!logical)continue;
  for(uint64_t a:low){uint64_t w=a^high[h];unsigned d=__builtin_popcountll(w);
   if(d<=14){count[d]++;if(!witness[d]){witness[d]=w;character[d]=logical;}}
  }
 }
 for(unsigned i=0;i<=14;i++)std::cout<<i<<" "<<count[i]<<" "<<witness[i]<<" "<<character[i]<<"\n";
}

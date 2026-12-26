// Exhaust 2^30 active X-centralizer words with actual logical labels.
// Retain only nontrivial logical words of active weight <=21.
#include <cstdint>
#include <array>
#include <iostream>
int main(){
 std::array<uint64_t,30> rows;for(auto&r:rows)if(!(std::cin>>r))return 1;
 uint64_t word=0,logical=0;std::array<uint64_t,22> count{},stab{};
 for(uint64_t i=1;i<(1ULL<<30);++i){
  unsigned j=__builtin_ctzll(i);word^=rows[j];if(j>=18)logical^=1ULL<<(j-18);
  unsigned w=__builtin_popcountll(word);
  if(w>21)continue;
  if(!logical){stab[w]++;continue;}count[w]++;
  std::cout<<w<<" "<<word<<" "<<logical<<"\n";
 }
 std::cerr<<"LOGICAL";for(auto x:count)std::cerr<<" "<<x;std::cerr<<"\nSTABILIZER";for(auto x:stab)std::cerr<<" "<<x;std::cerr<<"\n";
}

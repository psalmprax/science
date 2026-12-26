// Exhaustive Gray traversal of 2^30 X-centralizer words with logical labels.
// Exact low-weight X logical incidence by colex subset index; no stored codewords.
#include <cstdint>
#include <array>
#include <vector>
#include <iostream>
#include <cassert>
uint64_t C[64][5];
int main(){
 for(int n=0;n<64;n++){C[n][0]=1;for(int k=1;k<=4;k++)C[n][k]=(n?C[n-1][k-1]+C[n-1][k]:0);}
 std::array<uint64_t,30> rows;for(auto &r:rows)if(!(std::cin>>r))return 1;
 uint64_t word=0,logical=0;std::array<uint64_t,3> count{},stab{};
 std::vector<uint32_t> pair13(C[63][2]),tri13(C[63][3]),tri14(C[63][3]),quad13(C[63][4]),quad14(C[63][4]),quad15(C[63][4]);
 for(uint64_t i=1;i<(1ULL<<30);++i){
  unsigned j=__builtin_ctzll(i);word^=rows[j];if(j>=18)logical^=1ULL<<(j-18);
  unsigned w=__builtin_popcountll(word);
  if(w<13||w>15)continue;
  if(!logical){stab[w-13]++;continue;}count[w-13]++;
  unsigned p[15],n=0;uint64_t v=word;while(v){p[n++]=__builtin_ctzll(v);v&=v-1;}assert(n==w);
  for(unsigned a=0;a<w;a++)for(unsigned b=a+1;b<w;b++){
   if(w==13)pair13[C[p[a]][1]+C[p[b]][2]]++;
   for(unsigned c=b+1;c<w;c++){
    auto t=C[p[a]][1]+C[p[b]][2]+C[p[c]][3];
    if(w==13)tri13[t]++;else if(w==14)tri14[t]++;
    for(unsigned d=c+1;d<w;d++){
     auto q=t+C[p[d]][4];if(w==13)quad13[q]++;else if(w==14)quad14[q]++;else quad15[q]++;
    }
   }
  }
 }
 std::cout<<"COUNT";for(auto x:count)std::cout<<" "<<x;for(auto x:stab)std::cout<<" "<<x;std::cout<<"\n";
 for(auto *a:{&pair13,&tri13,&tri14,&quad13,&quad14,&quad15}){
  std::cout<<a->size();for(auto x:*a)std::cout<<" "<<x;std::cout<<"\n";
 }
}

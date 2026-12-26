// Count transformed physical low-weight logical-X words for T7/T8 attachment masks.
#include <cstdint>
#include <array>
#include <vector>
#include <iostream>
#include <fstream>
#include <cassert>
using U=uint64_t;
struct Word {U mask;unsigned weight;};
int main(int argc,char**argv){
 if(argc!=2)return 1;
 std::ifstream f(argv[1]);unsigned w,l;U v;std::vector<Word> words;
 while(f>>w>>v>>l){assert(w>=13&&w<=19&&l);words.push_back({v,w});}
 assert(words.size()==1023183);
 std::vector<std::pair<unsigned,U>> cand;
 while(std::cin>>w>>v)cand.push_back({w,v});
 std::vector<std::array<unsigned,7>> out(cand.size());
 #pragma omp parallel for schedule(dynamic,8)
 for(size_t i=0;i<cand.size();i++){
  U T=cand[i].second;unsigned size=__builtin_popcountll(T);auto &c=out[i];
  for(const auto&a:words){
   unsigned d=a.weight+size+1-2*__builtin_popcountll(a.mask&T);
   if(d<=12){assert(d>=6);c[d-6]++;}
  }
 }
 for(size_t i=0;i<cand.size();i++){std::cout<<cand[i].first<<" "<<cand[i].second;for(auto a:out[i])std::cout<<" "<<a;std::cout<<"\n";}
}

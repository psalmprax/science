// Monotone partial minweight<=7 certificate counts using exact active
// logical words wt13..21; T11/T12 missing higher active words, so survivors
// require independent direct physical enumeration through wt14.
#include <cstdint>
#include <array>
#include <vector>
#include <iostream>
#include <fstream>
#include <algorithm>
#include <cassert>
using U=uint64_t;
struct Word {U mask;unsigned weight;};
struct Candidate {unsigned z;U mask,limit;};
struct Result {U units;std::array<unsigned,13> counts;bool rejected;U witness;unsigned distance;};
U comb(unsigned n,unsigned k){if(k>n)return 0;U v=1;for(unsigned i=1;i<=k;i++)v=v*(n-i+1)/i;return v;}
int main(int argc,char**argv){
 if(argc!=2)return 1;
 std::ifstream f(argv[1]);unsigned w,l;U v;std::vector<Word> words;
 while(f>>w>>v>>l){assert(w>=13&&w<=21&&l);words.push_back({v,w});}
 assert(words.size()==6619455);
 std::stable_sort(words.begin(),words.end(),[](auto a,auto b){return a.weight<b.weight;});
 std::array<U,15> coeff{};
 for(unsigned d=2;d<=14;d++)for(unsigned e=1;e<=7;e++){
  U f=0;for(unsigned j=(d+1)/2;j<=std::min(e,d);j++){U n=comb(d,j)*comb(64-d,e-j);if(2*j==d)n/=2;f+=n;}
  U m=1;for(unsigned k=e;k<7;k++)m*=999;coeff[d]+=f*m;
 }
 std::vector<Candidate> cand;U limit;
 while(std::cin>>w>>v>>limit)cand.push_back({w,v,limit});
 std::vector<Result> out(cand.size());
 #pragma omp parallel for schedule(dynamic,8)
 for(size_t i=0;i<cand.size();i++){
  U T=cand[i].mask;unsigned size=__builtin_popcountll(T);auto &r=out[i];
  for(const auto&a:words){
   unsigned d=a.weight+size+1-2*__builtin_popcountll(a.mask&T);
   if(d<=14){
    assert(d>=2);r.counts[d-2]++;r.units+=coeff[d];
    if(r.units>cand[i].limit){r.rejected=true;r.witness=(a.mask^T)|(1ULL<<63);r.distance=d;break;}
   }
  }
 }
 for(size_t i=0;i<cand.size();i++){auto&r=out[i];std::cout<<cand[i].z<<" "<<cand[i].mask<<" "<<r.rejected<<" "<<r.units<<" "<<r.witness<<" "<<r.distance;for(auto a:r.counts)std::cout<<" "<<a;std::cout<<"\n";}
}

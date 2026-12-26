// Exact physical logical word counts through d=10 for T5/T6.
// All admitted active words up to d+t-1<=15 are present (12 and 14).
#include <cstdint>
#include <vector>
#include <array>
#include <iostream>
#include <cassert>
using U=uint64_t;
int main(){unsigned n,m;std::cin>>n>>m;std::vector<U> words(n),masks(m);std::vector<int> weight(n);for(unsigned i=0;i<n;i++){std::cin>>words[i];weight[i]=__builtin_popcountll(words[i]);}for(auto &t:masks)std::cin>>t;
 std::vector<std::array<unsigned,11>> out(m);
 #pragma omp parallel for schedule(static)
 for(unsigned i=0;i<m;i++){auto &a=out[i];a={};U T=masks[i];int t=__builtin_popcountll(T);assert(t==5||t==6);
  for(unsigned j=0;j<n;j++){int d=weight[j]+t+1-2*__builtin_popcountll(words[j]&T);if(d<=10)a[d]++;}
 }
 for(unsigned i=0;i<m;i++){std::cout<<masks[i];for(auto c:out[i])std::cout<<" "<<c;std::cout<<"\n";}
}

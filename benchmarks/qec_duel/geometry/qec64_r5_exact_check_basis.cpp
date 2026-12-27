// Exhaustive stabilizer codeword enumeration, retaining exact span per weight.
// Each lowest-weight span increment is a matroid-greedy certificate.
#include <cstdint>
#include <array>
#include <iostream>
#include <vector>
int main(){
 unsigned n,cap; if(!(std::cin>>n>>cap)||n>33||n==0||cap>64)return 1;
 using U=uint64_t;std::vector<U> r(n);for(auto& x:r)if(!(std::cin>>x))return 2;
 unsigned k=n/2;std::vector<U> l(U(1)<<k),h(U(1)<<(n-k));
 for(U i=1;i<l.size();i++)l[i]=l[i&(i-1)]^r[__builtin_ctzll(i)];
 for(U i=1;i<h.size();i++)h[i]=h[i&(i-1)]^r[k+__builtin_ctzll(i)];
 std::array<std::array<U,33>,65> piv{};
 std::array<std::vector<U>,65> raw;
 std::array<U,65> count{};
 // For each weight, retain an independent spanning subset, not all masks.
 for(U b=0;b<h.size();b++)for(U a=0;a<l.size();a++){
  U c=(b<<k)|a;if(!c)continue;
  unsigned w=__builtin_popcountll(l[a]^h[b]);count[w]++;
  if(w>cap||raw[w].size()==n)continue;
  U v=c;while(v){unsigned p=63-__builtin_clzll(v);if(piv[w][p])v^=piv[w][p];else{piv[w][p]=v;raw[w].push_back(c);break;}}
 }
 for(unsigned w=0;w<=64;w++){
   std::cout<<w<<" "<<count[w]<<" "<<raw[w].size();
   for(U c:raw[w])std::cout<<" "<<c;std::cout<<"\n";
 }
}

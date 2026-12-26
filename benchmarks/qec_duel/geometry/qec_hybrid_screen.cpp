// Exact compressed Z4 scores or deterministic sampled-group features.
#include <cstdint>
#include <vector>
#include <array>
#include <iostream>
#include <cassert>
#include <string>
using U=uint64_t;
struct G {uint64_t count;unsigned rank;std::array<U,8> r;};
int main(int argc,char**argv){
 bool full=argc>1&&std::string(argv[1])=="full"; uint64_t fixed; unsigned n,m,s;
 std::cin>>fixed>>n>>m>>s;std::vector<G> g(n);for(auto &a:g){std::cin>>a.count>>a.rank;assert(a.rank<=8);for(unsigned j=0;j<a.rank;j++)std::cin>>a.r[j];}
 std::vector<unsigned> idx(s);for(auto &i:idx){std::cin>>i;assert(i<n);}
 std::vector<U> masks(m);for(auto &a:masks)std::cin>>a;
 std::vector<std::array<uint64_t,8>> out(m);
 #pragma omp parallel for schedule(static)
 for(unsigned i=0;i<m;i++){
  auto T=masks[i]; auto &o=out[i];o={};
  auto hit=[&](const G&a){for(unsigned j=0;j<a.rank;j++)if(__builtin_parityll(T&a.r[j]))return false;return true;};
  if(full){o[0]=fixed;for(const auto&a:g)if(hit(a))o[0]+=a.count;}
  else for(unsigned j=0;j<s;j++)if(hit(g[idx[j]]))o[j%8]+=g[idx[j]].count;
 }
 for(unsigned i=0;i<m;i++){std::cout<<masks[i];for(unsigned j=0;j<(full?1:8);j++)std::cout<<" "<<out[i][j];std::cout<<"\n";}
}

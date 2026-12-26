// Exact dual weight histogram of multiple X-basis spectator attachments.
#include <cstdint>
#include <vector>
#include <array>
#include <iostream>
#include <cassert>
#include <omp.h>
int main(){
 unsigned k,m;std::cin>>k>>m;assert(k<=30&&m<=16);std::vector<uint64_t> rows(k),T(m);for(auto&r:rows)std::cin>>r;for(auto&r:T)std::cin>>r;
 unsigned a=k/2,b=k-a;std::vector<uint64_t> x(1u<<a),y(1u<<b);
 for(unsigned i=1;i<x.size();i++)x[i]=x[i&(i-1)]^rows[__builtin_ctz(i)];
 for(unsigned i=1;i<y.size();i++)y[i]=y[i&(i-1)]^rows[a+__builtin_ctz(i)];
 std::vector<std::array<uint64_t,65>> count(m);
 #pragma omp parallel
 {
  std::vector<std::array<uint64_t,65>> local(m);
  #pragma omp for schedule(static)
  for(unsigned j=0;j<y.size();j++)for(auto v:x){uint64_t w=v^y[j];unsigned d=__builtin_popcountll(w);for(unsigned i=0;i<m;i++)local[i][d+__builtin_parityll(w&T[i]) ]++;}
  #pragma omp critical
  for(unsigned i=0;i<m;i++)for(unsigned j=0;j<65;j++)count[i][j]+=local[i][j];
 }
 for(unsigned i=0;i<m;i++){uint64_t total=0;for(auto v:count[i])total+=v;assert(total==(1ULL<<k));for(auto v:count[i])std::cout<<v<<" ";std::cout<<"\n";}
}

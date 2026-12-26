// Exact binary code weight histogram using independent split-table enumeration.
#include <cstdint>
#include <vector>
#include <array>
#include <iostream>
#include <cassert>
#include <omp.h>
int main(){
 unsigned k;std::cin>>k;assert(k<=30);std::vector<uint64_t> rows(k);for(auto&r:rows)std::cin>>r;
 unsigned a=k/2,b=k-a;std::vector<uint64_t> x(1u<<a),y(1u<<b);
 for(unsigned i=1;i<x.size();i++)x[i]=x[i&(i-1)]^rows[__builtin_ctz(i)];
 for(unsigned i=1;i<y.size();i++)y[i]=y[i&(i-1)]^rows[a+__builtin_ctz(i)];
 std::array<uint64_t,64> count{};
 #pragma omp parallel
 {
  std::array<uint64_t,64> local{};
  #pragma omp for schedule(static)
  for(unsigned j=0;j<y.size();j++)for(auto v:x)local[__builtin_popcountll(v^y[j])]++;
  #pragma omp critical
  for(unsigned i=0;i<64;i++)count[i]+=local[i];
 }
 uint64_t total=0;for(auto v:count)total+=v;assert(total==(1ULL<<k));
 for(auto v:count)std::cout<<v<<" ";std::cout<<"\n";
}

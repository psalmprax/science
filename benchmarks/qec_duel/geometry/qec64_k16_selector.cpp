// Exact parity-span score for all nonzero k-bit logical-check selectors.
#include <cstdint>
#include <vector>
#include <iostream>
#include <algorithm>
#include <cassert>
using U=uint64_t;
struct Group {U weight;std::vector<U> rows;};
int main(){
 unsigned k,n;U fixed;std::cin>>k>>n>>fixed;assert(k<=20);
 std::vector<Group> groups(n);
 for(auto &g:groups){unsigned r;std::cin>>g.weight>>r;g.rows.resize(r);for(auto &v:g.rows)std::cin>>v;}
 std::vector<std::pair<U,unsigned>> scores((1u<<k)-1);
 #pragma omp parallel for schedule(dynamic,32)
 for(unsigned s=1;s<(1u<<k);s++){
  U score=fixed;
  for(const auto&g:groups){bool split=false;for(U v:g.rows)if(__builtin_parityll(v&s)){split=true;break;}if(!split)score+=g.weight;}
  scores[s-1]={score,s};
 }
 std::sort(scores.begin(),scores.end());
 for(auto [s,t]:scores)std::cout<<s<<" "<<t<<"\n";
}

// Exact integer compressed Z-score screen; no approximate selection.
#include <cstdint>
#include <array>
#include <vector>
#include <iostream>
using U=uint64_t;
struct Group {unsigned count,rank;std::array<U,5> rows;};
int main(){
 unsigned fixed,n;std::cin>>fixed>>n;std::vector<Group> groups(n);
 for(auto &g:groups){std::cin>>g.count>>g.rank;if(g.rank>5)return 2;for(unsigned i=0;i<g.rank;i++)std::cin>>g.rows[i];}
 U t;std::vector<U> masks;while(std::cin>>t)masks.push_back(t);
 std::vector<unsigned> scores(masks.size());
 #pragma omp parallel for schedule(dynamic,32)
 for(size_t i=0;i<masks.size();i++){
    unsigned score=fixed;
    for(const auto&g:groups){bool split=false;for(unsigned j=0;j<g.rank;j++)if(__builtin_parityll(masks[i]&g.rows[j])){split=true;break;}if(!split)score+=g.count;}
    scores[i]=score;
 }
 for(size_t i=0;i<masks.size();i++)std::cout<<scores[i]<<" "<<masks[i]<<"\n";
}

// Exact compressed Z-syndrome risk screen for X-basis spectator attachments.
// Every all-weight4 syndrome contributes a constant plus one iff the
// attachment is orthogonal to its error-difference span.
#include <cstdint>
#include <array>
#include <vector>
#include <iostream>
#include <algorithm>
#include <chrono>
#include <cassert>
#ifdef _OPENMP
#include <omp.h>
#endif
using U=uint64_t;
constexpr U FULL=(1ULL<<63)-1;
struct Group {unsigned count,rank;std::array<U,5> rows;};
inline U rot(U m,unsigned s){return s?((m<<s)&FULL)|(m>>(63-s)):m;}
inline U frob(U m){U a=0;while(m){unsigned q=__builtin_ctzll(m);m&=m-1;a|=1ULL<<((2*q)%63);}return a;}
bool canon(U m){
 U a=m;
 for(int k=0;k<6;k++){
  U v=a;while(v){unsigned q=__builtin_ctzll(v);v&=v-1;if(rot(a,(63-q)%63)<m)return false;}
  a=frob(a);
 }
 return true;
}
void subsets(int remain,int next,U mask,std::vector<U>& out){
 if(!remain){if(canon(mask))out.push_back(mask);return;}
 for(int j=next;j<=63-remain;j++)subsets(remain-1,j+1,mask|(1ULL<<j),out);
}
int main(int argc,char**argv){
 int w=argc>1?std::stoi(argv[1]):5;
 unsigned fixed,n;std::cin>>fixed>>n;std::vector<Group> groups(n);
 for(auto &g:groups){std::cin>>g.count>>g.rank;assert(g.rank<=5);for(unsigned i=0;i<g.rank;i++)std::cin>>g.rows[i];}
 std::vector<U> candidates;subsets(w-1,1,1,candidates);
 std::cerr<<"REP "<<w<<" "<<candidates.size()<<"\n";
 std::vector<std::pair<unsigned,U>> scores(candidates.size());
 #pragma omp parallel for schedule(dynamic,32)
 for(size_t i=0;i<candidates.size();i++){
  U T=candidates[i];unsigned score=fixed;
  for(const auto& g:groups){
   bool split=false;for(unsigned j=0;j<g.rank;j++)if(__builtin_parityll(T&g.rows[j])){split=true;break;}
   if(!split)score+=g.count;
  }
  scores[i]={score,T};
 }
 std::sort(scores.begin(),scores.end());
 for(auto [s,t]:scores)std::cout<<s<<" "<<t<<"\n";
}

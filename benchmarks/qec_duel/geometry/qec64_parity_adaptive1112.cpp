// Bounded deterministic exact Z-score adaptive neighborhood search for T7/T8.
#include <cstdint>
#include <array>
#include <vector>
#include <iostream>
#include <fstream>
#include <algorithm>
#include <random>
#include <unordered_set>
#include <cassert>
using U=uint64_t;
constexpr U FULL=(1ULL<<63)-1;
struct Group {unsigned count,rank;std::array<U,5> rows;};
inline U rot(U m,unsigned s){return s?((m<<s)&FULL)|(m>>(63-s)):m;}
inline U frob(U m){U a=0;while(m){unsigned q=__builtin_ctzll(m);m&=m-1;a|=1ULL<<((2*q)%63);}return a;}
U canonical(U m){
 U best=m,a=m;
 for(int k=0;k<6;k++){
  U v=a;while(v){unsigned q=__builtin_ctzll(v);v&=v-1;best=std::min(best,rot(a,(63-q)%63));}
  a=frob(a);
 }
 return best;
}
unsigned exact_score(U T,unsigned fixed,const std::vector<Group>&groups){
 unsigned score=fixed;
 for(const auto&g:groups){bool split=false;for(unsigned j=0;j<g.rank;j++)if(__builtin_parityll(T&g.rows[j])){split=true;break;}if(!split)score+=g.count;}
 return score;
}
using Rank=std::vector<std::pair<unsigned,U>>;
void score_new(const std::vector<U>&newmask,Rank&rank,unsigned fixed,const std::vector<Group>&groups){
 Rank r(newmask.size());
 #pragma omp parallel for schedule(dynamic,32)
 for(size_t i=0;i<newmask.size();i++)r[i]={exact_score(newmask[i],fixed,groups),newmask[i]};
 rank.insert(rank.end(),r.begin(),r.end());std::sort(rank.begin(),rank.end());
}
int main(int argc,char**argv){
 if(argc!=4)return 1;
 int w=std::stoi(argv[1]);unsigned fixed,n;std::cin>>fixed>>n;std::vector<Group> groups(n);
 for(auto &g:groups){std::cin>>g.count>>g.rank;assert(g.rank<=5);for(unsigned i=0;i<g.rank;i++)std::cin>>g.rows[i];}
 std::ifstream f(argv[2]);unsigned score;U mask;Rank seeds;while(f>>score>>mask && seeds.size()<2048)seeds.push_back({score,mask});
 std::mt19937_64 rng(261233+w);std::unordered_set<U> seen;std::vector<U> masks;Rank rank;
 auto add=[&](U x){if(__builtin_popcountll(x)!=w)return;x=canonical(x);if(seen.insert(x).second)masks.push_back(x);};
 for(auto [s,t]:seeds){U rem=FULL^t;while(rem){U b=rem&-rem;rem^=b;add(t|b);}}
 for(int i=0;i<100000;i++){U x=0;while(__builtin_popcountll(x)<w)x|=1ULL<<(rng()%63);add(x);}
 score_new(masks,rank,fixed,groups);std::cerr<<"INIT "<<w<<" "<<rank.size()<<" "<<rank[0].first<<" "<<rank[0].second<<"\n";
 for(int iter=0;iter<2;iter++){
  masks.clear();
  for(size_t i=0;i<std::min<size_t>(256,rank.size());i++){
   U t=rank[i].second,a=t;while(a){U b=a&-a;a^=b;U rem=FULL^t;while(rem){U c=rem&-rem;rem^=c;add((t^b)|c);}}
  }
  score_new(masks,rank,fixed,groups);std::cerr<<"SWAP "<<w<<" "<<iter<<" "<<rank.size()<<" "<<rank[0].first<<" "<<rank[0].second<<"\n";
 }
 std::ofstream out(argv[3]);for(auto [s,t]:rank)out<<s<<" "<<t<<"\n";
}

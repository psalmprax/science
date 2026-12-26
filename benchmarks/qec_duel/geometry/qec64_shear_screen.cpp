// Exact uint64 integer low-weight Z ML mass screen. No floating probability.
// Changed-column update toggles signature only for patterns containing target.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <tuple>
#include <unordered_map>
#include <vector>
using U=uint64_t; using V=uint32_t;
constexpr int N=63, R=19, B=1<<R, S=1<<(R+1);
using Cols=std::array<V,N>;
using Entry=std::pair<V,U>;
struct Search {
  Cols col;
  std::vector<U> mass;
  std::array<std::vector<Entry>,N> sites;
  U score=0,patterns=0;
  static constexpr U W[5]={9996000599960001ULL,999700029999ULL,99980001ULL,9999ULL,1ULL};
  explicit Search(Cols c):col(c),mass(S,0) {
    std::array<std::unordered_map<V,U>,N> local;
    int pos[4]={};
    auto rec=[&](auto&& self,int start,int d,V key)->void{
      U w=W[d]; mass[key]+=w;patterns++;
      for(int i=0;i<d;i++)local[pos[i]][key]+=w;
      if(d==4)return;
      for(int q=start;q<N;q++){pos[d]=q;self(self,q+1,d+1,key^col[q]);}
    };
    rec(rec,0,0,0);
    for(int q=0;q<N;q++){for(auto e:local[q])sites[q].push_back(e);std::sort(sites[q].begin(),sites[q].end());}
    for(int k=0;k<B;k++)score+=std::min(mass[k],mass[k+B]);
  }
  inline void adjust(V k,U w,bool add){
    U a=mass[k],b=mass[k^B],m=std::min(a,b);
    if(add)mass[k]=a+w;else{assert(a>=w);mass[k]=a-w;}
    U n=std::min(mass[k],b);
    if(n>=m)score+=n-m;else score-=m-n;
  }
  U move(int c,int t){
    U original=score;V shift=col[c];
    if(!shift)return score;
    for(auto [k,w]:sites[t]){adjust(k,w,false);adjust(k^shift,w,true);}
    U answer=score;
    for(auto it=sites[t].rbegin();it!=sites[t].rend();++it){auto [k,w]=*it;adjust(k^shift,w,false);adjust(k,w,true);}
    assert(score==original);return answer;
  }
  std::vector<std::tuple<U,int,int>> all(){
    std::vector<std::tuple<U,int,int>> a;
    for(int c=0;c<N;c++)for(int t=0;t<N;t++)if(c!=t)a.emplace_back(move(c,t),c,t);
    std::sort(a.begin(),a.end());return a;
  }
};
int main(int argc,char**argv){
  int beam=argc>1?std::stoi(argv[1]):4;
  Cols col;for(auto &x:col)if(!(std::cin>>x)||x>=S)return 1;
  Search base(col);auto a=base.all();
  std::cout<<"BASE "<<base.patterns<<" "<<base.score<<"\n";
  for(auto [s,c,t]:a)std::cout<<"ONE "<<s<<" "<<c<<" "<<t<<"\n";
  std::cout.flush();
  for(int i=0;i<beam&&i<(int)a.size();i++){
    auto [s,c,t]=a[i];Cols next=col;next[t]^=next[c];Search state(next);assert(state.score==s);
    auto b=state.all();for(auto [v,j,k]:b)std::cout<<"TWO "<<v<<" "<<c<<" "<<t<<" "<<j<<" "<<k<<"\n";
    std::cout.flush();
  }
}

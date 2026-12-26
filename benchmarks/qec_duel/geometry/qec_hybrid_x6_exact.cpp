// Enumerate complete ambiguous physical errors through weight 6, exact
// min-weight representative with smallest-mask ties, retaining logical classes.
#include <cstdint>
#include <vector>
#include <array>
#include <algorithm>
#include <iostream>
#include <cassert>
using U=uint64_t;
struct E{U mask;uint32_t syn;uint16_t log;uint8_t wt;};
int main(){
 unsigned n;U T;std::cin>>n>>T;assert(__builtin_popcountll(T)==6);
 std::vector<U> words(n);for(auto&w:words)std::cin>>w;
 std::array<uint32_t,64> sy;std::array<uint16_t,64> lg;for(auto&v:sy)std::cin>>v;for(auto&v:lg){unsigned a;std::cin>>a;assert(a<65536);v=a;}
 std::array<uint64_t,13> lh{};std::vector<U> errors;errors.reserve(28000000);
 auto logical=[&](U w){unsigned d=__builtin_popcountll(w);if(d>12)return;assert(d==9||d==11||d==12);lh[d]++;
  for(U a=w;;a=(a-1)&w){unsigned x=__builtin_popcountll(a),y=d-x;int max=6-int(std::max(x,y));if(max>=0){errors.push_back(a);if(max>=1){U out=~w;while(out){U b=out&-out;out^=b;errors.push_back(a|b);}assert(max<=1);}}if(!a)break;}
 };
 for(U w:words){if(__builtin_popcountll(w)==12)logical(w);logical((w^T)|(1ULL<<63));}
 std::sort(errors.begin(),errors.end());errors.erase(std::unique(errors.begin(),errors.end()),errors.end());std::vector<E> a(errors.size());
 #pragma omp parallel for schedule(static)
 for(size_t i=0;i<errors.size();i++){U w=errors[i];uint32_t s=0;uint16_t l=0;unsigned wt=__builtin_popcountll(w);while(w){unsigned q=__builtin_ctzll(w);w&=w-1;s^=sy[q];l^=lg[q];}assert(wt<=6);a[i]={errors[i],s,l,uint8_t(wt)};}
 std::vector<U>().swap(errors);
 std::sort(a.begin(),a.end(),[](const E&x,const E&y){if(x.syn!=y.syn)return x.syn<y.syn;if(x.wt!=y.wt)return x.wt<y.wt;return x.mask<y.mask;});
 std::array<uint64_t,7> fail{},total{};uint64_t groups=0;
 for(size_t i=0;i<a.size();){size_t j=i+1;while(j<a.size()&&a[j].syn==a[i].syn)j++;assert(j-i>=2);groups++;for(size_t k=i;k<j;k++){total[a[k].wt]++;if(a[k].log!=a[i].log)fail[a[k].wt]++;}i=j;}
 std::cout<<"groups "<<groups<<" errors "<<a.size()<<"\nlogical";for(auto c:lh)std::cout<<" "<<c;std::cout<<"\nfail";for(auto c:fail)std::cout<<" "<<c;std::cout<<"\ntotal";for(auto c:total)std::cout<<" "<<c;std::cout<<"\n";
}

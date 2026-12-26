// Independent bounded C++ verifier for selected cyclic CSS X and Z cosets.
// stdin: number of X checks, X masks, number of Z checks, Z masks, LX, LZ.
#include <cstdint>
#include <iostream>
#include <vector>
#include <unordered_set>
#include <unordered_map>
#include <array>
#include <functional>
#include <algorithm>
#include <stdexcept>
using U=uint64_t;
static int parity(U a){return __builtin_parityll(a);}
static int weight(U a){return __builtin_popcountll(a);}
static U signature(U e,const std::vector<U>& rows){U out=0;for(size_t i=0;i<rows.size();++i)out|=U(parity(e&rows[i]))<<i;return out;}
int main(){
 int nx,nz;std::cin>>nx;
 if(nx!=23)return 2;
 std::vector<U> sx(nx);for(auto& x:sx)std::cin>>x;std::cin>>nz;
 if(nz!=40)return 3;
 std::vector<U> sz(nz);for(auto& z:sz)std::cin>>z;U lx,lz;std::cin>>lx>>lz;
 U word=lx;int d=64;std::vector<U> minwords;U size=U(1)<<nx;
 for(U i=0;i<size;++i){if(i)word^=sx[__builtin_ctzll(i)];int w=weight(word);if(w<d){d=w;minwords.clear();}if(w==d)minwords.push_back(word);}
 if(d!=14)return 4;
 std::unordered_set<U> errors;
 for(U v:minwords){
  std::vector<U> pos;for(int q=0;q<63;++q)if((v>>q)&1)pos.push_back(U(1)<<q);
  for(unsigned mask=0;mask<(1U<<14);++mask)if(__builtin_popcount(mask)==7){U a=0;for(int j=0;j<14;++j)if((mask>>j)&1)a|=pos[j];errors.insert(a);}
 }
 std::unordered_map<U,std::array<U,2>> xc;
 for(U e:errors)++xc[signature(e,sz)][parity(e&lz)];
 U xfail=0;for(auto& pair:xc){auto c=pair.second;if(!c[0]||!c[1])return 5;xfail+=std::min(c[0],c[1]);}
 std::vector<U> col(63);for(int q=0;q<63;++q)col[q]=signature(U(1)<<q,sx)|(U(parity((U(1)<<q)&lx))<<nx);
 const U ns=U(1)<<nx,s_mask=ns-1;
 std::vector<uint8_t> low(ns,0);std::vector<U> lowword(ns,0);std::vector<uint32_t> high0(ns,0),high1(ns,0);
 bool ok=true;U witness=0,total=0;
 std::function<void(int,int,U,U,bool)> walk=[&](int from,int left,U v,U sig,bool last){
  if(left==0){U s=sig&s_mask;int c=int(sig>>nx);if(!last){
    uint8_t tag=uint8_t(1+c);
    if(low[s]&&low[s]!=tag)ok=false;
    low[s]=tag;lowword[s]=v;
   }else{
    ++total;if(c)++high1[s];else ++high0[s];
    if(!witness&&low[s]&&low[s]!=1+c)witness=lowword[s]^v;
   }return;}
  for(int q=from;q<=63-left;++q)walk(q+1,left-1,v|(U(1)<<q),sig^col[q],last);
 };
 for(int w=0;w<5;++w)walk(0,w,0,0,false);if(!ok)return 6;
 walk(0,5,0,0,true);U zfail=0,maxg=0;
 for(U s=0;s<ns;++s){maxg=std::max(maxg,U(high0[s])+high1[s]);zfail+=(low[s]==1?high1[s]:low[s]==2?high0[s]:std::min(high0[s],high1[s]));}
 std::cout<<"{\"x_min_distance\":"<<d<<",\"x_minimum_words\":"<<minwords.size()<<",\"x_weight7_failure_count\":"<<xfail<<",\"x_ambiguous_weight7_error_masks\":"<<errors.size()<<",\"z_weight5_patterns\":"<<total<<",\"z_weight5_failure_count\":"<<zfail<<",\"z_max_group\":"<<maxg<<",\"z_logical_witness\":\""<<witness<<"\",\"z_witness_weight\":"<<weight(witness)<<"}\n";
}

// Independent deterministic proof of zero-control gates on the parsed KMB
// source. Abstract values are exact XORs of opaque unique symbols. Unknown
// products/oversize sums are conservatively abstracted to fresh symbols.
// Hashes only choose cache buckets: exact full operand equality is required.
// Cache eviction loses precision, never establishes an equality.
#include <bits/stdc++.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
using namespace std;using W=uint64_t;
uint32_t u32(const char*p){uint32_t v;memcpy(&v,p,4);return v;}
uint64_t u64(const char*p){uint64_t v;memcpy(&v,p,8);return v;}
constexpr int CAP=24;
struct V{
 array<uint32_t,CAP>a{};uint8_t n=0;
 bool operator==(const V&b)const{return n==b.n&&equal(a.begin(),a.begin()+n,b.a.begin());}
 bool operator<(const V&b)const{return lexicographical_compare(a.begin(),a.begin()+n,b.a.begin(),b.a.begin()+b.n);}
 bool zero()const{return n==0;}
 bool one()const{return n==1&&a[0]==1;}
};
uint32_t nextid=1;
V atom(){if(nextid==UINT32_MAX)throw runtime_error("symbol exhaustion");V v;v.n=1;v.a[0]=++nextid;return v;}
V ONE(){V v;v.n=1;v.a[0]=1;return v;}
W mix(W x){x^=x>>30;x*=0xbf58476d1ce4e5b9ull;x^=x>>27;x*=0x94d049bb133111ebull;return x^(x>>31);}
W hashv(const V&v){W z=0;for(int i=0;i<v.n;i++)z=mix(z^v.a[i]);return z;}
struct Entry{V a,b;uint32_t id=0;char op=0;};
vector<Entry>cache(1<<19);
W hits=0,misses=0,overflowed=0;
V opaque(V a,V b,char op){
 if(b<a)swap(a,b);auto&e=cache[mix(hashv(a)^(hashv(b)<<1)^op)&(cache.size()-1)];
 if(e.id&&e.op==op&&e.a==a&&e.b==b){hits++;V v;v.n=1;v.a[0]=e.id;return v;}
 misses++;V v=atom();e={a,b,v.a[0],op};return v;
}
V xorf(const V&a,const V&b){
 if(a.zero())return b;if(b.zero())return a;if(a==b)return {};
 V z;int i=0,j=0;
 while(i<a.n||j<b.n){
  if(i<a.n&&j<b.n&&a.a[i]==b.a[j]){i++;j++;continue;}
  if(z.n==CAP){overflowed++;return opaque(a,b,'+');}
  z.a[z.n++]=(j==b.n||(i<a.n&&a.a[i]<b.a[j]))?a.a[i++]:b.a[j++];
 }
 return z;
}
bool complements(const V&a,const V&b){
 if(a.n==b.n+1&&a.a[0]==1)return equal(a.a.begin()+1,a.a.begin()+a.n,b.a.begin());
 if(b.n==a.n+1&&b.a[0]==1)return equal(b.a.begin()+1,b.a.begin()+b.n,a.a.begin());
 return false;
}
V andf(const V&a,const V&b){
 if(a.zero()||b.zero()||complements(a,b))return {};
 if(a.one())return b;if(b.one()||a==b)return a;
 return opaque(a,b,'*');
}
int main(int argc,char**argv){
 if(argc!=2)return 1;int fd=open(argv[1],O_RDONLY);struct stat st;if(fd<0||fstat(fd,&st))return 2;
 const char*p=(const char*)mmap(0,st.st_size,PROT_READ,MAP_PRIVATE,fd,0);if(p==MAP_FAILED)return 3;
 int nq=u32(p+20),nb=u32(p+24),nr=u32(p+28);size_t pos=104;
 vector<bool>fixed(nq,false);for(int i=0;i<nr;i++){if(u64(p+pos)!=0)return 4;auto n=u64(p+pos+8);pos+=16;
  unsigned sl=u32(p+pos),nv=u32(p+pos+4);
  for(unsigned j=0;j<nv;j++){uint32_t w=u32(p+pos+8+sl+4*j);if(w&0x80000000u)fixed.at(w&0x7fffffffu)=true;}pos+=n;}
 array<const char*,12>sec{};array<W,12>n{};while(pos<(size_t)st.st_size){int k=u64(p+pos);n.at(k)=u64(p+pos+8);sec.at(k)=p+pos+16;pos+=16+n.at(k);}
 vector<V>v(nq),bits(nb),guards{ONE()};for(int i=0;i<nq;i++)if(fixed[i])v[i]=atom();for(auto&b:bits)b=atom();
 W c3=0,c2=0,c1=0,cbit=0,ccond=0,scanned=0,proved=0;
 for(W i=0;i<n[1];i++){
  unsigned o=(unsigned char)sec[1][i],base=o&127;V guard=guards.back();
  if(o&128)guard=andf(guard,bits.at(u32(sec[9]+4*ccond++)));
  if(o==129){guards.push_back(guard);continue;}if(o==1){if(guards.size()==1)return 5;guards.pop_back();continue;}
  int k=(base&48)/16,q[3]={};if(k==3){for(int j=0;j<3;j++)q[j]=u32(sec[j+2]+4*c3);c3++;}
  else if(k==2){q[0]=u32(sec[5]+4*c2);q[1]=u32(sec[6]+4*c2);c2++;}
  else if(k==1){q[0]=u32(sec[7]+4*c1);c1++;}
  int bit=base&64?u32(sec[8]+4*cbit++):-1;
  auto tog=[&](int a,const V&d){v[a]=xorf(v[a],andf(guard,d));};
  if(base==49||base==48){
   scanned++;V product=andf(v[q[0]],v[q[1]]);if(base==48)product=andf(product,v[q[2]]);
   if(andf(guard,product).zero()){cout<<i<<" "<<base<<" "<<q[0]<<" "<<q[1]<<" "<<q[2]<<"\n";proved++;}
  }
  switch(base){
  case 17:tog(q[0],ONE());break;
  case 33:tog(q[1],v[q[0]]);break;
  case 49:tog(q[2],andf(v[q[0]],v[q[1]]));break;
  case 34:{V d=andf(guard,xorf(v[q[0]],v[q[1]]));v[q[0]]=xorf(v[q[0]],d);v[q[1]]=xorf(v[q[1]],d);break;}
  case 50:{V d=andf(andf(guard,v[q[0]]),xorf(v[q[1]],v[q[2]]));v[q[1]]=xorf(v[q[1]],d);v[q[2]]=xorf(v[q[2]],d);break;}
  case 80:tog(q[0],v[q[0]]);bits[bit]=xorf(bits[bit],andf(guard,xorf(bits[bit],atom())));break;
  case 64:bits[bit]=xorf(bits[bit],andf(guard,bits[bit]));break;
  case 65:bits[bit]=xorf(bits[bit],andf(guard,xorf(bits[bit],ONE())));break;
  case 66:bits[bit]=xorf(bits[bit],guard);break;
  case 0:case 16:case 32:case 48:break;
  default:return 6;
  }
 }
 if(guards.size()!=1||c3*4!=n[2]||c2*4!=n[5]||c1*4!=n[7]||cbit*4!=n[8]||ccond*4!=n[9])return 7;
 cerr<<"exact zero proof: scanned "<<scanned<<" proved "<<proved<<" symbols "<<nextid<<" cache_hits "<<hits<<" cache_misses "<<misses<<" overflow "<<overflowed<<"\n";
}

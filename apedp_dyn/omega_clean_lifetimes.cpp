// Exact clean-ancilla intervals for KMB v2. Reuse the conservative symbolic
// semantics; opaque values never imply equality without identical operands.
// Each released wire is |0> on every basis branch, including classical guards.
// All phase and measurement events remain scheduled; no event is dropped.
#define main omega_arity_entry
#include "omega_exact_arity.cpp"
#undef main
int main(int argc,char**argv){
 if(argc!=3&&argc!=4)return 1;
 int fd=open(argv[1],O_RDONLY);struct stat st{};if(fd<0||fstat(fd,&st)||st.st_size<104)return 2;
 const char*p=(const char*)mmap(0,st.st_size,PROT_READ,MAP_PRIVATE,fd,0);if(p==MAP_FAILED||u32(p+16)!=2)return 3;
 int nq=u32(p+20),nb=u32(p+24),nr=u32(p+28);size_t pos=104;
 if(nq<1||nb<0||nr<0)return 4;
 vector<bool>fixed(nq,false);for(int i=0;i<nr;i++){if(pos+16>size_t(st.st_size)||u64(p+pos)!=0)return 4;auto n=u64(p+pos+8);pos+=16;
  if(n<8||n>size_t(st.st_size)-pos)return 4;
  unsigned sl=u32(p+pos),nv=u32(p+pos+4);if(8+W(sl)+4*W(nv)!=n)return 4;
  for(unsigned j=0;j<nv;j++){uint32_t w=u32(p+pos+8+sl+4*j);if(w&0x80000000u)fixed.at(w&0x7fffffffu)=true;}pos+=n;}
 array<const char*,12>sec{};array<W,12>n{};while(pos<(size_t)st.st_size){if(pos+16>size_t(st.st_size))return 4;auto k=u64(p+pos),z=u64(p+pos+8);if(k<1||k>11||sec[k]||z>size_t(st.st_size)-pos-16)return 4;n[k]=z;sec[k]=p+pos+16;pos+=16+z;}
 if(n[1]!=u64(p+32))return 4;
 vector<V>v(nq),bits(nb),guards{ONE()};for(int i=0;i<nq;i++)if(fixed[i])v[i]=atom();for(auto&b:bits)b=atom();
 vector<W>start(nq,UINT64_MAX);W c3=0,c2=0,c1=0,cbit=0,ccond=0,closures=0,unitary=0,resets=0,peak_at=0,peak_steps=0;
 int live=0,peak=0,f=count(fixed.begin(),fixed.end(),true);ofstream out(argv[2]);if(!out)return 8;
 ofstream noops;if(argc==4){noops.open(argv[3]);if(!noops)return 8;}
 W removable=0,costed=0;
 for(W i=0;i<n[1];i++){
  unsigned o=(unsigned char)sec[1][i],base=o&127;V guard=guards.back();
  if(o&128){if(ccond*4+4>n[9])return 4;guard=andf(guard,bits.at(u32(sec[9]+4*ccond++)));}
  if(o==129){guards.push_back(guard);continue;}if(o==1){if(guards.size()==1)return 5;guards.pop_back();continue;}
  int k=(base&48)/16,q[3]={};if(k==3){for(int j=0;j<3;j++){if(c3*4+4>n[j+2])return 4;q[j]=u32(sec[j+2]+4*c3);}c3++;}
  else if(k==2){if(c2*4+4>n[5]||c2*4+4>n[6])return 4;q[0]=u32(sec[5]+4*c2);q[1]=u32(sec[6]+4*c2);c2++;}
  else if(k==1){if(c1*4+4>n[7])return 4;q[0]=u32(sec[7]+4*c1);c1++;}
  int bit=-1;if(base&64){if(cbit*4+4>n[8])return 4;bit=u32(sec[8]+4*cbit++);if(bit<0||bit>=nb)return 4;}
  for(int j=0;j<k;j++){int w=q[j];if(w<0||w>=nq)return 4;if(!fixed[w]&&start[w]==UINT64_MAX){if(!v[w].zero())return 9;start[w]=i;++live;}}
  if(live>peak){peak=live;peak_at=i;peak_steps=0;}if(live==peak)++peak_steps;
  // Only unconditional, exact identity unitaries; leave measurements and
  // all classical/guard columns intact. Keep source arity and opcode receipt.
  if(o==base&&guards.size()==1&&argc==4){
   bool drop=false;
   switch(base){
   case 16:drop=v[q[0]].zero();break;
   case 32:drop=andf(v[q[0]],v[q[1]]).zero();break;
   case 48:drop=andf(andf(v[q[0]],v[q[1]]),v[q[2]]).zero();break;
   case 33:drop=v[q[0]].zero();break;
   case 49:drop=andf(v[q[0]],v[q[1]]).zero();break;
   case 34:drop=v[q[0]]==v[q[1]];break;
   case 50:drop=andf(v[q[0]],xorf(v[q[1]],v[q[2]])).zero();break;
   }
   if(drop){noops<<i<<'\t'<<base<<'\n';++removable;if(base==48||base==49||base==50)++costed;}
  }
  auto tog=[&](int a,const V&d){v[a]=xorf(v[a],andf(guard,d));};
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
  for(int j=0;j<k;j++){int w=q[j];if(!fixed[w]&&start[w]!=UINT64_MAX&&v[w].zero()){
    bool r=base==80&&guard.one();out<<w<<'\t'<<start[w]<<'\t'<<i+1<<'\t'<<(r?"HMR":"ZERO")<<'\n';start[w]=UINT64_MAX;--live;++closures;if(r)++resets;else ++unitary;
  }}
 }
 if(guards.size()!=1||c3*4!=n[2]||c3*4!=n[3]||c3*4!=n[4]||c2*4!=n[5]||c2*4!=n[6]||c1*4!=n[7]||cbit*4!=n[8]||ccond*4!=n[9])return 7;
 for(int w=0;w<nq;w++)if(start[w]!=UINT64_MAX){out<<w<<'\t'<<start[w]<<'\t'<<n[1]<<"\tEND\n";++closures;}
 if(!out)return 8;
 cerr<<"{\"instructions\":"<<n[1]<<",\"fixed\":"<<f<<",\"intervals\":"<<closures<<",\"exact_zero_closures\":"<<unitary<<",\"reset_closures\":"<<resets<<",\"peak_scratch\":"<<peak<<",\"peak_at\":"<<peak_at<<",\"peak_steps\":"<<peak_steps<<",\"total_width\":"<<f+peak<<",\"identity_gates\":"<<removable<<",\"costed_identity_gates\":"<<costed<<"}\n";
}

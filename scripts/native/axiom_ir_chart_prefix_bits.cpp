// Independent KMB2 basis-value evaluator for a 64-lane prefix.
// It deliberately does not claim phase correctness or quantum-state equivalence.
// Only X-basis measurement supplies random outcomes; basis values reset to zero.
// Guarded phase-only gates affect no basis values.
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <array>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
using U=uint64_t;
static uint32_t rd32(const char*p){uint32_t x;memcpy(&x,p,4);return x;}
static U rd64(const char*p){U x;memcpy(&x,p,8);return x;}
static U random_word(U &s){U z=(s+=0x9e3779b97f4a7c15ull);z=(z^(z>>30))*0xbf58476d1ce4e5b9ull;z=(z^(z>>27))*0x94d049bb133111ebull;return z^(z>>31);}
int main(int argc,char**argv){
 try {
  if(argc!=4)throw std::runtime_error("usage: source.kmb packed-input.bin output.bin");
  int fd=open(argv[1],O_RDONLY);struct stat st{}; if(fd<0||fstat(fd,&st)||st.st_size<104)throw std::runtime_error("source");
  auto *p=(const char*)mmap(nullptr,st.st_size,PROT_READ,MAP_PRIVATE,fd,0);if(p==MAP_FAILED)throw std::runtime_error("mmap");
  const auto size=U(st.st_size);unsigned nq=rd32(p+20),nb=rd32(p+24),nr=rd32(p+28);U off=104;
  if(rd32(p+16)!=2||nq!=889||nb!=155314||nr!=4165)throw std::runtime_error("header");
  for(unsigned j=0;j<nr;++j){if(off+16>size||rd64(p+off)!=0)throw std::runtime_error("register");
   U n=rd64(p+off+8);off+=16;if(n>size-off)throw std::runtime_error("register bounds");off+=n;}
  std::array<const char*,12> col{};std::array<U,12> n{};
  while(off<size){if(size-off<16)throw std::runtime_error("column header");U k=rd64(p+off),l=rd64(p+off+8);off+=16;if(k<1||k>11||col[k]||l>size-off)throw std::runtime_error("column");col[k]=p+off;n[k]=l;off+=l;}
  for(unsigned j=1;j<=11;++j)if(!col[j])throw std::runtime_error("missing column");
  const U cut=15160278;
  if(cut>=n[1]||static_cast<unsigned char>(col[1][cut])!=50)throw std::runtime_error("cut");
  std::vector<U> v(nq),b(nb),guard{~U(0)};
  std::ifstream in(argv[2],std::ios::binary);
  U seed;in.read(reinterpret_cast<char*>(&seed),8);in.read(reinterpret_cast<char*>(v.data()),8*nq);in.read(reinterpret_cast<char*>(b.data()),8*nb);
  if(!in||in.peek()!=EOF)throw std::runtime_error("input size");
  U idx3=0,idx2=0,idx1=0,idxb=0,idxc=0;
  auto operand=[&](unsigned c,U idx,unsigned limit){if(4*idx+4>n[c])throw std::runtime_error("column bounds");auto x=rd32(col[c]+4*idx);if(x>=limit)throw std::runtime_error("operand bounds");return x;};
  for(U i=0;i<cut;++i){
   const unsigned op=static_cast<unsigned char>(col[1][i]);const unsigned base=op&127;U mask=guard.back();
   if(op&128)mask&=b[operand(9,idxc++,nb)];
   if(op==129){guard.push_back(mask);continue;}
   if(op==1){if(guard.size()<=1)throw std::runtime_error("guard underflow");guard.pop_back();continue;}
   unsigned q[3]={};switch((base>>4)&3){
    case 3:for(unsigned j=0;j<3;++j)q[j]=operand(2+j,idx3,nq);++idx3;break;
    case 2:q[0]=operand(5,idx2,nq);q[1]=operand(6,idx2,nq);++idx2;break;
    case 1:q[0]=operand(7,idx1++,nq);break;
    default:break;
   }
   unsigned cb=0;if(base&64)cb=operand(8,idxb++,nb);
   switch(base){
    case 17:v[q[0]]^=mask;break;
    case 33:v[q[1]]^=mask&v[q[0]];break;
    case 49:v[q[2]]^=mask&v[q[0]]&v[q[1]];break;
    case 34:{U d=mask&(v[q[0]]^v[q[1]]);v[q[0]]^=d;v[q[1]]^=d;}break;
    case 50:{U d=mask&v[q[0]]&(v[q[1]]^v[q[2]]);v[q[1]]^=d;v[q[2]]^=d;}break;
    case 18:v[q[0]]&=~mask;break;
    case 80:v[q[0]]&=~mask;b[cb]=(b[cb]&~mask)|(random_word(seed)&mask);break;
    case 64:b[cb]&=~mask;break;
    case 65:b[cb]|=mask;break;
    case 66:b[cb]^=mask;break;
    case 0:case 16:case 32:case 48:break;
    default:throw std::runtime_error("unsupported gate");
   }
  }
  if(guard.size()!=1)throw std::runtime_error("unbalanced cut");
  std::ofstream out(argv[3],std::ios::binary);
  for(unsigned i=840;i<=863;++i)out.write(reinterpret_cast<const char*>(&v[i]),8);
  out.write(reinterpret_cast<const char*>(&v[874]),8);if(!out)throw std::runtime_error("output");
  munmap(const_cast<char*>(p),size);close(fd);return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}
}

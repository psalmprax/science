"""Independent exact arithmetic checker for finite independent fault-location bounds.

It checks arithmetic and supplied census; physical channel/decoder coverage must
be proven separately by independently replaying the circuit signatures.
"""
from fractions import Fraction


def require(ok,msg):
    if not ok:raise ValueError(msg)


def verify(rows,claim):
    require(isinstance(rows,list) and bool(rows),"missing location groups")
    total=bad=sq=Fraction(0)
    count=0;seen=set()
    for r in rows:
        require(set(r)=={"p","count","bad_mass"} and type(r["count"]) is int and r["count"]>0,
                "location group domain")
        p,b=Fraction(r["p"]),Fraction(r["bad_mass"]);n=r["count"]
        require(0<p<=1 and 0<=b<=p*n and p not in seen,"invalid or duplicate group")
        seen.add(p);count+=n;total+=p*n;sq+=p*p*n;bad+=b
    pair=(total*total-sq)/2
    require(pair>=0,"pair union")
    upper=min(Fraction(1),bad+pair)
    result=dict(locations=count,total_probability=str(total),bad_single_mass=str(bad),
                pair_union=str(pair),upper=str(upper))
    require(result==claim,"exact certificate mismatch")
    return result


def verify_bridge(path,ops):
    require(len(path)>=2 and len(set(path))==len(path),"path domain")
    # Independent binary-vector truth-table linear map using row masks.
    for i in range(len(path)):
        state={x:int(j==i) for j,x in enumerate(path)}
        for a,b in ops:
            require(a in state and b in state and abs(path.index(a)-path.index(b))==1,"nonlocal operation")
            state[b]^=state[a]
        expected={x:int(j==i) for j,x in enumerate(path)}
        expected[path[-1]]^=expected[path[0]]
        require(state==expected,"nonrestoring bridge")
    return True


def verify_css(n,sx,sz,k,dx,dz):
    require(type(n)is int and 1<=n<=15 and all(0<r<1<<n for r in (*sx,*sz)),"CSS domain")
    def span(rows):
        s={0}
        for r in rows:s|={x^r for x in s}
        return s
    x,z=span(sx),span(sz)
    require(not any((a&b).bit_count()%2 for a in sx for b in sz),"noncommuting")
    require((1<<k)*len(x)*len(z)==1<<n,"logical dimension")
    result=[]
    for checks,stabs in ((sz,x),(sx,z)):
        d=min(v.bit_count() for v in range(1,1<<n) if v not in stabs and
              not any((v&r).bit_count()%2 for r in checks))
        result.append(d)
    require(result==[dx,dz],"distance mismatch")
    return True

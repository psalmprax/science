"""Independent R11 finite combinatorial and rigorous truncated-channel checks."""
from fractions import Fraction
from itertools import product
from .nexus_qec_r10_hardware import verify_css as verify_css_exact

def require(c,m):
    if not c:raise ValueError(m)

def verify_intervals(total,agents,examples):
    require(type(total)is int and type(agents)is int and total>=agents>0,"domain")
    # Independent quotient/remainder derivation verifies endpoints and sizes.
    q=total//agents;r=total-q*agents
    for s,lo,hi in examples:
        require(type(s)is int and 0<=s<agents,"agent")
        expected=(s*(q+1), (s+1)*(q+1)) if s<r else (r*(q+1)+(s-r)*q,r*(q+1)+(s-r+1)*q)
        require((lo,hi)==expected and lo<hi,"interval")
    require(r*(q+1)+(agents-r)*q==total,"coverage")
    return dict(total=total,agents=agents,small_size=q,large_size=q+1,large_count=r)

def verify_schedule(n,edges,layers):
    """Compare full reversible extraction map on every basis vector, not only input zeros."""
    flat=[tuple(e) for layer in layers for e in layer]
    require(sorted(flat)==sorted(map(tuple,edges)) and len(flat)==len(set(flat)),"edge census")
    for layer in layers:
        ids=[a for e in layer for a in e]
        require(len(ids)==len(set(ids)) and all(type(q)is int and 0<=q<n for q in ids),"collision")
    for i in range(n):
        def simulate(ops):
            w=1<<i
            for a,b in ops:
                if w>>a&1:w^=1<<b
            return w
        require(simulate(flat)==simulate(edges),"non-equivalent schedule")
    return True

def verify_interval_mass(locations,states,scale,decision,claim):
    """Independent lower-mass dynamic program, integer floor per transition.
    The verifier replays the *same retained support* but computes each retained
    entry by reverse XOR lookup, not the producer's forward accumulation.
    """
    require(type(scale)is int and scale>0 and scale.bit_length()<=128,"scale")
    mass={0:scale}
    require(len(states)==len(locations),"stage census")
    for loc,keep in zip(locations,states):
        require(isinstance(keep,list) and keep==sorted(set(keep)),"support canonical")
        require(all(type(k)is int and k>=0 and type(p)is int and 0<=p<=scale for k,p in loc) and sum(p for _,p in loc)<=scale,"probability lower masses")
        nxt={}
        for k in keep:
            require(type(k)is int and k>=0,"state")
            v=sum(mass.get(k^s,0)*p for s,p in loc)//scale
            require(v>0,"zero retained state")
            nxt[k]=v
        mass=nxt
    good=sum(v for k,v in mass.items() if decision(k))
    out=dict(retained_mass=str(Fraction(sum(mass.values()),scale)),success_lower=str(Fraction(good,scale)),
             failure_upper=str(1-Fraction(good,scale)))
    require(out==claim,"certificate mismatch")
    return out

def verify_dense_mass(original_locations,n,chosen,quantized,decision,scale,claim):
    """Independent projected-channel verifier, exact signed int64 arithmetic.
    Checks quantization against original rational probabilities before reverse
    XOR gather. All accumulators are bounded by scale² <=2^62.
    """
    import numpy as np
    require(type(n)is int and 1<=len(chosen)<=14 and len(set(chosen))==len(chosen) and all(type(i)is int and 0<=i<n for i in chosen),"projection")
    require(type(scale)is int and 1<=scale<=1<<31 and len(original_locations)==len(quantized),"scale or locations")
    m=1<<len(chosen);v=np.zeros(2*m,dtype=np.int64);v[0]=scale
    indices=np.arange(2*m,dtype=np.int64)
    for loc,q in zip(original_locations,quantized):
        d={0:Fraction(1)}
        require(sum((p for _,p in loc),Fraction())<=1,"original categorical simplex")
        for sig,p in loc:
            require(type(sig)is int and 0<=sig<1<<(n+1) and type(p)is Fraction and 0<=p<=1,"original alternative")
            reduction=(sig>>n)*m
            for i,j in enumerate(chosen):
                if sig&(1<<j):reduction|=1<<i
            d[0]-=p;d[reduction]=d.get(reduction,Fraction())+p
        require(all(p>=0 for p in d.values()) and sum(d.values())==1,"simplex")
        want=[(k,(p.numerator*scale)//p.denominator)for k,p in sorted(d.items()) if p*scale>=1]
        require(q==want,"quantization")
        acc=np.zeros_like(v)
        for k,p in q:acc+=p*v[indices^k]
        v=acc//scale
    require(len(decision)==m and all(x in (0,1)for x in decision),"decoder domain")
    lower=sum(int(v[i+int(d)*m])for i,d in enumerate(decision))
    out=dict(retained_mass=str(Fraction(int(v.sum()),scale)),success_lower=str(Fraction(lower,scale)),failure_upper=str(1-Fraction(lower,scale)))
    require(out==claim,"exact bound")
    return out

def verify_linear_optimum(n,edges,goal,layers,depth,count):
    """Independent breadth-by-depth dynamic programming for a small reversible map."""
    from itertools import combinations
    require(type(n)is int and 2<=n<=4,"bounded linear proof")
    primitive=tuple(tuple(e)for e in edges)
    possible=[(e,)for e in primitive]
    for k in range(2,n//2+1):
        possible.extend(x for x in combinations(primitive,k)if len(set(sum(x,())))==2*k)
    initial=tuple(1<<j for j in range(n))
    def follow(s,l):
        v=list(s)
        for a,b in l:v[b]^=v[a]
        return tuple(v)
    s=initial
    for layer in layers:
        l=tuple(tuple(e)for e in layer);require(l in possible or tuple(reversed(l))in possible,"nonlocal layer");s=follow(s,l)
    require(s==tuple(goal)and len(layers)==depth and sum(map(len,layers))==count,"witness")
    frontier={initial:0};seen={initial}
    for d in range(1,depth+1):
        nxt={}
        for state,c in frontier.items():
            for l in possible:
                v=follow(state,l)
                if v not in seen:nxt[v]=min(nxt.get(v,10**9),c+len(l))
        if tuple(goal)in nxt:
            require(d==depth and nxt[tuple(goal)]==count,"suboptimal depth or depth-conditioned gates")
            return True
        seen.update(nxt);frontier=nxt
    raise ValueError("goal unreachable")

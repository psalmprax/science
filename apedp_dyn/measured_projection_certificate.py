"""Independent symbolic verification of measured terminal projection.

Checks the emitted gates over input symbols, independent product tags, and
independent HMR outcomes. The caller separately proves the source tensor and
entry domain. This checker does not import circuit synthesis.
"""
from __future__ import annotations

def _ids(x):
    while x:
        t=x&-x;yield t.bit_length()-1;x^=t

def _xor(xs):
    a=0
    for x in xs:a^=x
    return a

def _basis(xs):
    b={};r=[]
    for x in xs:
        v=x;c=1<<len(r)
        while v:
            k=v.bit_length()-1
            if k not in b:b[k]=(v,c);r.append(x);break
            y,z=b[k];v^=y;c^=z
    return b,r

def _rep(x,b):
    c=0
    while x:
        k=x.bit_length()-1
        if k not in b:raise AssertionError('nonlinear control not in source parity span')
        y,z=b[k];x^=y;c^=z
    return c

def verify_measured_projection(n,constant_index,product_offset,schedule,trace,operations):
    if not __debug__:raise RuntimeError('Assertions required')
    C=1<<constant_index;B=product_offset;W=schedule['peak']
    ts=[tuple(int(s,16) if isinstance(s,str) else s for s in t) for t in schedule['terms']]
    rows=[int(s,16) if isinstance(s,str) else s for s in schedule['linear_outputs']]
    sv=schedule['source_survivors'];ms=schedule['source_measurements']
    v=[1<<i for i in range(n)]+[0]*(W-n);cl={};phase={};outcomes=0;ti=0;events=0
    def addphase(bits,x):
        for k in _ids(bits):phase[k]=phase.get(k,0)^x
    def prod(x,y,i):
        assert 0<=i<len(ts)
        a,b,_=ts[i];forms=[a&~C,b&~C]
        basis,r=_basis(forms);assert len(r)<=2
        u,w,aa,bb=map(lambda z:_rep(z&~C,basis),(x,y,a,b))
        vals=[];pvals=[]
        for z in range(1<<len(r)):
            ev=lambda c,j:((c&z).bit_count()%2)^bool(j&C)
            vals.append(int(ev(u,x)&ev(w,y)));pvals.append(int(ev(aa,a)&ev(bb,b)))
        def affine(v):
            c=v[0];co=[v[1<<i]^c for i in range(len(r))]
            if any(v[k]!=(c^_xor(co[i] for i in _ids(k))) for k in range(len(v))):return None
            return (C if c else 0)^_xor(r[i] for i,x in enumerate(co) if x)
        d=affine(vals)
        if d is not None:return d
        d=affine([a^b for a,b in zip(vals,pvals)])
        assert d is not None
        return d^(1<<(B+i))
    assert len(trace)==len(ts)
    for k,(op,q,b,g) in enumerate(operations):
        while ti<len(trace) and k>=trace[ti]['end']:ti+=1
        in_term=ti<len(trace) and trace[ti]['start']<=k<trace[ti]['end']
        assert all(0<=a<W for a in q) and len(set(q))==len(q)
        if op=='X':assert g is None;v[q[0]]^=C
        elif op=='CX':assert g is None;v[q[1]]^=v[q[0]]
        elif op=='SWAP':assert g is None;v[q[0]],v[q[1]]=v[q[1]],v[q[0]]
        elif op=='CCX':
            assert g is None and in_term
            v[q[2]]^=prod(v[q[0]],v[q[1]],ti);events+=1
        elif op in ('NEG','Z','CZ'):
            assert g is not None and g in cl
            x=C if op=='NEG' else v[q[0]] if op=='Z' else prod(v[q[0]],v[q[1]],ti)
            if op=='CZ':assert in_term;events+=1
            addphase(cl[g],x)
        elif op=='HMR':
            assert g is None and b is not None and b not in cl
            cl[b]=1<<outcomes;addphase(cl[b],v[q[0]]);v[q[0]]=0;outcomes+=1
        elif op=='BIT_STORE0':assert g is None;cl[b]=0
        elif op=='BIT_INVERT':assert g is not None and g in cl and b in cl;cl[b]^=cl[g]
        else:raise AssertionError(op)
    for i,(_,_,w) in enumerate(ts):
        for q in _ids(w):rows[q]^=1<<(B+i)
    assert v[:len(sv)]==[rows[q] for q in sv] and not any(v[len(sv):])
    expected={}
    for q,b in ms:
        assert b in cl
        for k in _ids(cl[b]):expected[k]=expected.get(k,0)^rows[q]
    assert {k:v for k,v in phase.items() if v}=={k:v for k,v in expected.items() if v}
    _,r=_basis([cl[b] for q,b in ms]);assert len(r)==len(ms)
    return dict(verified=True,width=W,gates_checked=len(operations),product_events=events,
                independent_hmr_outcomes=outcomes,original_measurement_rank=len(r),
                all_symbolic_outputs=True,all_symbolic_phases=True)

"""Independent overlap and interval-clique certificate for fixed lifetimes."""
from collections import defaultdict

def verify_allocation(intervals,result):
    if sorted(tuple(r) for r in intervals)!=sorted(tuple(r[:4]) for r in result["allocation"]):raise ValueError("interval mismatch")
    byslot=defaultdict(list);events=defaultdict(int)
    for q,a,b,kind,s in result["allocation"]:
        if not 0<=a<b or not 0<=s<result["slots"]:raise ValueError("range")
        byslot[s].append((a,b));events[a]+=1;events[b]-=1
    for r in byslot.values():
        r.sort()
        if any(b>c for (_,b),(c,_) in zip(r,r[1:])):raise ValueError("collision")
    k=peak=0
    for x in sorted(events):
        k+=events[x];peak=max(k,peak)
    if k or peak!=result["slots"] or peak!=result["peak"]:raise ValueError("nonoptimal/incorrect")
    w=result["witness"]
    owners=[q for q,a,b,_ in intervals if a<=w<b] if w is not None else []
    if len(owners)!=peak or len(set(owners))!=peak:raise ValueError("clique")
    return {"status":"EXACT_FIXED_LIFETIME_COLORING","peak_slots":peak,"witness_gate":w,"witness_wires":owners,"interval_count":len(intervals)}

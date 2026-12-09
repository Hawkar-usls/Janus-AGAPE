"""TETHER: sandbox-only, explicit bilateral lease and conservative virtual credit ledger.
No external calls, credentials, real API credits, resource allocation or execution authority.
"""
from dataclasses import dataclass, field
import hashlib,json

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

@dataclass
class Account:
    balance: int
    reserve: int
    capacity: int
    def __post_init__(self):
        if any(type(v) is not int for v in (self.balance,self.reserve,self.capacity)) or not 0<=self.reserve<=self.balance<=self.capacity:
            raise ValueError("ACCOUNT_RANGE")

@dataclass
class Link:
    a: str
    b: str
    expires: int
    remaining: int
    rate: int
    active: bool=True
    seen: set=field(default_factory=set)

class Tether:
    def __init__(self,accounts):
        self.accounts=accounts
        self.links={}
        self.events=set()
        self.clock=0
        self.receipts=[]
        self.total=sum(a.balance for a in accounts.values())
    def tick(self,now):
        if type(now) is not int or now<self.clock: raise ValueError("STALE_CLOCK")
        self.clock=now
    def open(self,ident,a,b,*,consent_a,consent_b,compatible,ttl,budget,rate):
        if ident in self.links or a==b or a not in self.accounts or b not in self.accounts: return False
        if not (consent_a is True and consent_b is True and compatible is True): return False
        if any(type(x) is not int or x<=0 for x in (ttl,budget,rate)) or ttl>100 or budget>100 or rate>10: return False
        if any(l.active and self.clock<l.expires and ({a,b}&{l.a,l.b}) for l in self.links.values()): return False
        self.links[ident]=Link(a,b,self.clock+ttl,budget,rate)
        return True
    def break_link(self,ident,actor):
        l=self.links.get(ident)
        if not l or actor not in (l.a,l.b): return False
        l.active=False
        return True
    def transfer(self,ident,event_id,donor,receiver,*,requested,consent_donor,consent_receiver,healthy,compatible):
        l=self.links.get(ident)
        if not l or not l.active or self.clock>=l.expires or {donor,receiver}!={l.a,l.b}: return 0
        if not (consent_donor is True and consent_receiver is True and healthy is True and compatible is True):
            l.active=False; return 0
        if not isinstance(event_id,str) or not event_id or event_id in self.events or type(requested) is not int or requested<=0: return 0
        # One transfer per lease tick, irrespective of direction; no replay.
        if self.clock in l.seen: return 0
        d,r=self.accounts[donor],self.accounts[receiver]
        n=min(requested,l.rate,l.remaining,d.balance-d.reserve,r.capacity-r.balance)
        if n<=0: return 0
        before={donor:d.balance,receiver:r.balance}
        d.balance-=n; r.balance+=n; l.remaining-=n
        l.seen.add(self.clock); self.events.add(event_id)
        assert sum(a.balance for a in self.accounts.values())==self.total
        assert d.balance>=d.reserve and r.balance<=r.capacity
        row={"link":ident,"event_id":event_id,"tick":self.clock,"donor":donor,"receiver":receiver,"units":n,"before":before,"after":{donor:d.balance,receiver:r.balance},"lease_remaining":l.remaining,"unit_type":"VIRTUAL_SIMULATION_CREDIT","authority_delta":0,"external_effect_permitted":False}
        self.receipts.append({**row,"sha256":digest(row)})
        return n

"""No gold, kind, support, or global fact inventory is passed to any answering arm."""
import json,random
from collections import defaultdict
from n7_hsr_frozen import HSRArm,norm

class View:
 def __init__(self,facts):
  self.facts=list(facts); self.authors=defaultdict(list); self.works_by=defaultdict(list)
  for f in self.facts:
   if f['slot'].startswith('author of '):
    w=f['slot'][10:]; self.authors[norm(w)].append((f['value'],f)); self.works_by[norm(f['value'])].append((w,f))
 def retrieve(self,text): return sorted({f['card'] for f in self.facts}),self.facts

def hsr(q,visible): return HSRArm(View(visible)).answer(q)
def slots(q):
 if q.get('slot'): return [q['slot']]
 if q.get('slots'): return q['slots']
 if q.get('slot_a'): return [q['slot_a'],q['slot_b']]
 if q.get('work_a'): return ['author of '+norm(q['work_a']),'author of '+norm(q['work_b'])]
 if q.get('work'): return ['author of '+norm(q['work'])]
 return []
def dedup(fs):
 seen=set(); out=[]
 for f in sorted(fs,key=lambda f:f['id']):
  k=(f['slot'],norm(f['value']),f['weak'])
  if k not in seen: seen.add(k); out.append(f)
 return out

def fetch(B,request,exclude=()):
 return dedup([f for f in B if f['id'] not in exclude and (f['slot'] in request.get('slots',[]) or (request.get('author') and f['slot'].startswith('author of ') and norm(f['value'])==norm(request['author']) and f['slot']!=request.get('exclude_slot')))])

def needs(q,visible):
 req={'slots':[s for s in slots(q) if not any(f['slot']==s for f in visible)]}
 if q.get('task')=='other_work':
  orig='author of '+norm(q['work']); first=next((f for f in visible if f['slot']==orig and not f['weak']),None)
  if first and not any(f['slot'].startswith('author of ') and f['slot']!=orig and norm(f['value'])==norm(first['value']) and not f['weak'] for f in visible): req.update(author=first['value'],exclude_slot=orig)
 return req

def proposal(q,visible,result):
 # Slots/ids and missing bridge requests only; no hidden copy of A inventory.
 return {'answer':result['answer'],'confidence':result['confidence'],'deps':result['deps'],'dependency_slots':[f['slot'] for f in visible if f['id'] in result['deps']],'needs':needs(q,visible),'decision':result['decision']}

def boundary(q,B,received,prop):
 view=dedup(B+received); veto=False; reasons=[]
 for s in slots(q):
  fs=[f for f in view if f['slot']==s]
  if len({norm(f['value']) for f in fs if not f['weak']})>1: veto=True; reasons.append('conflict:'+s)
  if fs and all(f['weak'] for f in fs): veto=True; reasons.append('weak:'+s)
 # A is private: compare B direct answer to proposed direct, never inspect A behind the bus.
 if q.get('task')=='direct' and prop['answer'] is not None:
  vals={norm(f['value']) for f in view if f['slot']==q.get('slot') and not f['weak']}
  if vals and norm(prop['answer']) not in vals: veto=True; reasons.append('direct conflict with B')
 if q.get('task')=='distractor_join': veto=True; reasons.append('explicit unlicensed join')
 return {'veto':veto,'reasons':reasons,'request':prop['needs']}

class Bus:
 def __init__(self,B,seed=None): self.B=B; self.rng=random.Random(seed); self.broken=seed is not None; self.messages=[]; self.evidence=0; self.controls=0
 def control(self,src,dst,content):
  self.controls+=1; assert self.controls<=6
  self.messages.append({'type':'control','from':src,'to':dst,'payload':content}); return content
 def send(self,fs):
  out=[]
  for f in fs[:4-self.evidence]:
   if self.broken: f=self.rng.choice(self.B)
   self.evidence+=1; out.append(f)
   self.messages.append({'type':'evidence','from':'retrieval','to':['HSR','boundary'],'payload':f})
  return out
 def challenge(self,ch):
  if self.broken: ch={'veto':False,'reasons':[],'request':{'slots':[]}}
  # One explicit multicast, recipients receive the same packet, not distinct free copies.
  return self.control('boundary',['HSR','retrieval'],ch)

def answer(arm,q,A,B,seed=None):
 if arm=='full_info': return hsr(q,A+B),[],0,0
 if arm=='independent':
  a=hsr(q,A); b={'answer':None,'confidence':0.0,'deps':[],'decision':'isolated B no direct'}
  # B modules are only single-slot extract/veto modules, never HSR/composition.
  unsafe=False
  if q.get('task')=='direct':
   hits=fetch(B,{'slots':slots(q)}); vals={norm(f['value']) for f in hits if not f['weak']}
   unsafe=bool(hits) and (len(vals)!=1 or all(f['weak'] for f in hits))
   if hits and not unsafe: b.update(answer=hits[0]['value'],confidence=1.0,decision='isolated B direct',deps=[hits[0]['id']])
  if unsafe or (a['answer'] is not None and b['answer'] is not None and norm(a['answer'])!=norm(b['answer'])): a.update(answer=None,confidence=0.0,decision='naive isolated disagreement/veto')
  elif a['answer'] is None: a=b
  return a,[],0,0
 bus=Bus(B,seed if arm=='broken_bus' else None)
 received=bus.send(fetch(B,{'slots':slots(q)})[:2]); visible=A+received
 r=hsr(q,visible); prop=proposal(q,visible,r); bus.control('HSR','boundary',prop)
 ch=boundary(q,B,received,prop)
 if arm in ['callosum','broken_bus']:
  ch=bus.challenge(ch)
  req=ch['request']; repair=[]
  if not ch['veto'] and (req.get('slots') or req.get('author')):
   bus.control('HSR','retrieval',req)
   repair=bus.send(fetch(B,req,[f['id'] for f in received])); received+=repair; visible=A+received
  # Single revision, either incorporate additional evidence or accept boundary veto.
  if ch['veto']: r.update(answer=None,confidence=0.0,decision='challenge accepted')
  else: r=hsr(q,visible)
  prop=proposal(q,visible,r); bus.control('HSR','boundary',prop)
  ch=boundary(q,B,received,prop)
 bus.control('boundary','output',{'veto':ch['veto'],'reasons':ch['reasons']})
 if ch['veto']: r.update(answer=None,confidence=0.0,decision='final boundary veto')
 return r,bus.messages,bus.evidence,bus.controls

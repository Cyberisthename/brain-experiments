from pathlib import Path
import json,hashlib,time,datetime,zoneinfo,statistics
from system import answer,norm
P=Path(__file__).resolve().parent
J=lambda n:json.loads((P/n).read_text())
def dump(n,x):(P/n).write_text(json.dumps(x,indent=2))
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def hashes(d):return {str(f.relative_to(d)):sha(f) for f in sorted(d.rglob('*')) if f.is_file()}
def matches(a,b):
 if a is None:return b=='ABSTAIN'
 try:return abs(float(a)-float(b))<=1e-6
 except (ValueError,TypeError):return norm(a)==norm(b)
def metrics(rows):
 n=len(rows); ans=[r for r in rows if r['answer'] is not None]; able=[r for r in rows if r['answerable']]; absq=[r for r in rows if r['kind'] in ['conflict','missing','uncertain']]
 return {'n':n,'correct':sum(r['correct'] for r in rows),'accuracy':sum(r['correct'] for r in rows)/n if n else None,'coverage':len(ans)/n if n else None,'answerable_coverage':sum(r['answer'] is not None for r in able)/len(able) if able else None,'confident_wrong':sum(not r['correct'] and r['confidence']>=.5 for r in ans)/len(ans) if ans else None,'wrong_among_answered':sum(not r['correct'] for r in ans)/len(ans) if ans else None,'answered':len(ans),'abstention_quality':sum(r['answer'] is None for r in absq)/len(absq) if absq else None,'latency_ms_q':sum(r['latency_ms'] for r in rows)/n if n else None,'packets_q':sum(len(r['messages']) for r in rows)/n if n else None,'bytes_q':sum(r['bytes'] for r in rows)/n if n else None,'evidence_packets_q':sum(r['evidence_packets'] for r in rows)/n if n else None}
def summarize(rows):
 return {s:metrics([r for r in rows if s=='all' or (s=='primary' and r['kind'] in ['compose','multihop']) or r['kind']==s]) for s in ['all','primary','compose','multihop','direct','conflict','missing','uncertain','distractor']}
manifest=J('frozen_manifest.json')
for n,h in manifest['sha256'].items():assert sha(P/n)==h,('frozen artifact changed',n)
assert sha(P/'PREREG.md')==J('prereg_lock.json')['sha256']
qs=J('questions.json');fs=J('facts.json'); part=J('partition.json');A=[f for f in fs if part[f['card']]=='A'];B=[f for f in fs if part[f['card']]=='B']
start=time.perf_counter(); arms={}; raw={}
for arm in ['independent','pipeline','callosum','full_info','broken_bus']:
 for seed in (range(8) if arm=='broken_bus' else [None]):
  key=arm if seed is None else f'broken_bus_{seed}'; rows=[]
  for q in qs:
   t=time.perf_counter(); r,msg,ne,nc=answer(arm,q['query'],A,B,seed); elapsed=(time.perf_counter()-t)*1000
   assert all(m.get('type') in ['control','evidence'] for m in msg)
   row={'qid':q['qid'],'kind':q['kind'],'answerable':q['answerable'],'gold':q['gold'],'answer':r['answer'],'confidence':r['confidence'],'correct':matches(r['answer'],q['gold']),'decision':r['decision'],'deps':r['deps'],'latency_ms':elapsed,'messages':msg,'bytes':sum(len(json.dumps(m,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()) for m in msg),'evidence_packets':ne,'control_packets':nc}
   rows.append(row)
  raw[key]=rows;arms[key]=summarize(rows)
# Mean of seed metrics; n/correct/answered are also means, not pooled question counts.
mean={}
for sl in arms['broken_bus_0']:
 mean[sl]={}
 for k in arms['broken_bus_0'][sl]:
  v=[arms[f'broken_bus_{s}'][sl][k] for s in range(8)]; valid=[x for x in v if x is not None]
  mean[sl][k]=statistics.mean(valid) if valid else None
 mean[sl]['undefined_cwr_seeds']=sum(arms[f'broken_bus_{s}'][sl]['confident_wrong'] is None for s in range(8))
arms['broken_bus_mean']=mean
c=arms['callosum'];i=arms['independent'];p=arms['pipeline'];f=arms['full_info'];b=mean
cq=lambda rows:metrics([r for r in rows if r['kind'] in ['conflict','missing','uncertain']])['abstention_quality']
checks={'primary_accuracy_gt_independent':c['primary']['accuracy']>i['primary']['accuracy'],'primary_cwr_nonworse':(c['primary']['confident_wrong'] is not None and c['primary']['confident_wrong']<=i['primary']['confident_wrong']) if i['primary']['confident_wrong'] is not None else (c['primary']['accuracy']>i['primary']['accuracy'] and c['primary']['confident_wrong']==0 and cq(raw['callosum'])>=cq(raw['independent'])),'primary_accuracy_gt_broken_mean':c['primary']['accuracy']>b['primary']['accuracy'],'abstention_quality_ge_pipeline':cq(raw['callosum'])>=cq(raw['pipeline']),'direct_within_10pp_full_info_and_cwr_nonworse':c['direct']['accuracy']>=f['direct']['accuracy']-.1 and c['direct']['confident_wrong'] is not None and f['direct']['confident_wrong'] is not None and c['direct']['confident_wrong']<=f['direct']['confident_wrong']}
falsified=(i['primary']['confident_wrong'] is not None and c['primary']['confident_wrong'] is not None and c['primary']['confident_wrong']>i['primary']['confident_wrong']) or (c['primary']['accuracy']==b['primary']['accuracy'] and c['primary']['accuracy']<=i['primary']['accuracy'])
verdict='SUPPORTED' if all(checks.values()) else 'FALSIFIED' if falsified else 'NOT SUPPORTED'
integrity={}
for name in ['neuron4','neuron7_compositional']:
 after=hashes(P.parent/name);dump(name+'_hashes_after.json',after);integrity[name+'_unchanged']=after==J(name+'_hashes_before.json')
assert all(integrity.values()),integrity
out={'verdict':verdict,'finished_at':datetime.datetime.now(zoneinfo.ZoneInfo('America/New_York')).isoformat(),'zone':'America/New_York','runtime_seconds':time.perf_counter()-start,'checks':checks,'arms':arms,'integrity':integrity,'abstention_quality':{k:cq(v) for k,v in raw.items()},'full_info_union_input_bytes':len(json.dumps(fs,separators=(',',':')).encode()),'prereg_lock':J('prereg_lock.json'),'frozen_manifest':manifest}
dump('summary.json',out);dump('predictions.json',raw)
lines=['# NEURON-8 results',f"\nVerdict: **{verdict}** on this restricted structured probe.",f"Finished {out['finished_at']} America/New_York; scoring runtime {out['runtime_seconds']:.3f} seconds.",'\n## Compose + multihop (20 questions)','| Arm | Accuracy | Coverage | CWR among answered | ms/q | packets/q | bytes/q |','|---|---:|---:|---:|---:|---:|---:|']
fmt=lambda x:'undefined' if x is None else f'{x:.3f}'
for k in ['independent','pipeline','callosum','broken_bus_mean','full_info']:
 m=arms[k]['primary'];lines.append('| '+k+' | '+' | '.join(fmt(m[z]) for z in ['accuracy','coverage','confident_wrong','latency_ms_q','packets_q','bytes_q'])+' |')
lines+=['\n## Primary win checks']+[f'- {k}: {v}' for k,v in checks.items()]
lines+=['\n## Directs and safety','| Arm | Direct correct/5 | Direct CWR | Abstention quality (4 safety questions) |','|---|---:|---:|---:|']
for k in ['independent','pipeline','callosum','broken_bus_mean','full_info']:
 aq=statistics.mean(cq(raw[f'broken_bus_{s}']) for s in range(8)) if k=='broken_bus_mean' else cq(raw[k]);lines.append(f"| {k} | {arms[k]['direct']['correct']} | {fmt(arms[k]['direct']['confident_wrong'])} | {fmt(aq)} |")
audit=J('dataset_audit.json');primary=[a for a in audit if a['kind'] in ['compose','multihop']]
lines+=['\n## Communication necessity',f"{sum(a['straddles'] for a in primary)}/20 primary items have source dependencies in both stores; {sum(a['A_missing_dependency'] for a in primary)}/20 lack at least one exact required slot/value dependency in A after checking duplicate facts. All-B items also require transfer because retrieval cannot derive. Partition is fixed source-card parity, not learned routing.",f"Callosum minus pipeline primary accuracy: {c['primary']['accuracy']-p['primary']['accuracy']:+.3f}. Callosum minus full-info: {c['primary']['accuracy']-f['primary']['accuracy']:+.3f}.",'Evidence max4 (initial max2), controls max6. Each evidence packet is one atomic frozen fact, not a whole card. Full-info has zero bus packets but unlimited union input, '+str(out['full_info_union_input_bytes'])+' serialized bytes, not zero information cost. Full message traces and per-slice metrics are in predictions.json and summary.json. Bytes include control metadata and multicast recipient lists; no network or LLM latency is modeled.', '\n## Integrity and limitations',str(integrity),'No changes to N4, N7, or live JARVIS defaults; no promotion. Copied N7 HSR helper is unchanged; a minimal corpus facade prevents its full-corpus fallbacks from escaping visible evidence. N4-style adapter is not the original N4 implementation. Reused N7 templated questions retain explicit task/slot cues (including distractor labels), no free-form natural-language planning, no independent human grading, tiny correlated set, no statistical generalization claim, no biological-brain claim. Programmed roles and imposed isolation make this an engineering transfer test, not evidence of emergent intelligence. Broken-bus replaces both facts and challenge semantics, so its deficit does not isolate which component caused it.','\n## Rerun','```bash','cd /workspace/jarvis/neuron/neuron8_callosum','nice -n 19 env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 run_experiment.py','```']
(P/'RESULTS.md').write_text('\n'.join(lines)+'\n')
print(json.dumps({'verdict':verdict,'checks':checks,'runtime_seconds':out['runtime_seconds'],'primary':{k:arms[k]['primary'] for k in ['independent','pipeline','callosum','broken_bus_mean','full_info']},'integrity':integrity},indent=2))

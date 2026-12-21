from pathlib import Path
import json,hashlib,shutil
P=Path(__file__).resolve().parent; S=P.parent/'neuron7_compositional'
def dump(n,x): (P/n).write_text(json.dumps(x,indent=2))
for n in ['cards.json','facts.json']: shutil.copyfile(S/n,P/n)
shutil.copyfile(S/'system.py',P/'n7_hsr_frozen.py')
qs=json.loads((S/'questions.json').read_text())
for q in qs:
 if q['query']['task'] in ['conflict_probe','uncertain_probe']: q['query']['task']='direct'
dump('questions.json',qs)
fs=json.loads((P/'facts.json').read_text()); cards=json.loads((P/'cards.json').read_text()); C={c['id']:c for c in cards}
part={c['id']:('A' if int(c['id'].rsplit(':',1)[1])%2 else 'B') for c in cards}; dump('partition.json',part)
audit=[]
for q in qs:
 for s in q['support']:
  assert C[s['card']]['text'][s['span'][0]:s['span'][1]]==s['raw'],(q['qid'],s)
 stores=sorted({part[s['card']] for s in q['support']})
 # Alternate exact slot/value records may duplicate an evidence dependency in A.
 deps=[]
 for s in q['support']:
  hits=[f for f in fs if f['slot']==s['slot'] and str(f['value']).casefold()==str(s['value']).casefold()]
  deps.append({'slot':s['slot'],'available_stores':sorted({part[f['card']] for f in hits})})
 audit.append({'qid':q['qid'],'kind':q['kind'],'support_stores':stores,'straddles':len(stores)>1,'dependency_availability':deps,'A_missing_dependency':any('A' not in d['available_stores'] for d in deps)})
dump('dataset_audit.json',audit)
dump('settings.json',{'initial_evidence_max':2,'total_retrieval_evidence_max':4,'control_max':6,'seeds':list(range(8)),'confidence_threshold':0.5,'source':'corrected frozen N7 31 questions; two probe task labels directized','partition':'card line parity odd A/even B'})
print('audit',len(qs),'questions;',sum(a['straddles'] for a in audit if a['kind'] in ['compose','multihop']),'of 20 primary straddle;',sum(a['A_missing_dependency'] for a in audit if a['kind'] in ['compose','multihop']),'primary lack an A dependency')

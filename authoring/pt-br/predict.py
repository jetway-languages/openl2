import runpy,sys
from openl2.courses.portuguese_analysis import portuguese_interpretation
from pathlib import Path
exec(Path('/workspace/scratch/build.py').read_text().split("if 'lint' in sys.argv:")[0])
from openl2.courses.libraries import load_library,match_dependencies
from openl2.courses.linguistic_analysis import LinguisticAnalysis
from collections import defaultdict
inv=load_library(Path('libraries/pt-br'))[1].compile()
plan={s.split('|')[0] for s in (S/'plus'/(V+'.skill')).read_text().splitlines() if s}
if V=="b1":plan.update(w for e,m in items for w in e["lessons"][0]["concepts"] if w in {x["id"] for y in skills.values() for x in y["concepts"]})
if len(sys.argv)>2: plan=set(sys.argv[2:])
pairs={h.authoring_id:(k,h) for k in inv.skills for h in k.concepts if h.examples and h.authoring_id in plan}
schedule={w:j for j,(e,m) in enumerate(items) for w in e['lessons'][0]['concepts']}
texts=set()
for e,m in items:
 l=e['lessons'][0]
 for x in l['exercises']:texts.add(x['text'])
 for x in e['lessons'][1:]:
  for ct in x.get('scenario',x.get('role_play',{}).get('example_scenario',{})).get('turns',[]):
   if ct.get('expect'):texts.add(ct['expect'])
store=correct.data;old=read('checked') if (S/'checked').exists() else {}
store.update(old)
unf=[t for t in texts if t not in store]
if unf:
 aa=analyze_texts(unf,L,AnalyzerConfig(provider='spacy',model='pt_core_news_sm'))
 old.update({a.text:a.model_dump(mode='json') for a in aa})
 save('checked',old);store.update(old)
hit=defaultdict(list)
for j,(e,m) in enumerate(items):
 sl=e['id'].split('.')[-1]
 for l in e['lessons']:
  for x in l.get('exercises',[]) + [ct for ct in l.get('scenario',l.get('role_play',{}).get('example_scenario',{})).get('turns',[]) if ct.get('expect')]:
   key='expect' if x.get('expect') else 'text'
   s=x[key];prev=len(correct.ops)
   correct.amend(dict(task=e['id']),l,x,key)
   a=LinguisticAnalysis.model_validate(correct.ops[-1]['analysis'] if len(correct.ops)>prev else store[s])
   a=portuguese_interpretation(a)
   for w,(k,h) in pairs.items():
    if schedule.get(w,1000)<=j or len(hit[w])>18:continue
    ms=match_dependencies(f'concept:{k.key}.{h.key}',h,None,a,None,set(),language=L,lexical_features={})
    if ms:hit[w].append((sl,s))
for w in pairs:
 if hit[w]:print(w, str(len(hit[w])),' '.join(dict.fromkeys(x[0] for x in hit[w]))[:112],hit[w][0][1][:50])

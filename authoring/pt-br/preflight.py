def lint(env):
 from openl2.courses.portuguese_analysis import portuguese_interpretation
 import re
 from common import S,L,read,save
 from openl2.courses.libraries import load_library,match_dependencies
 from openl2.courses.linguistic_analysis import LinguisticAnalysis
 from openl2.courses.analyzers import analyze_texts,AnalyzerConfig
 from pathlib import Path
 correct=env['correct'];store=correct.data
 allitems=env['items']
 curr={e['id']:[e,m] for e,m in read('active'+env['V'])}
 items=[(e,m) for e,m in allitems if curr.get(e['id'])!=[e,m] or 'all' in env['sys'].argv]
 print('reviewing',len(items),flush=True)
 inv=load_library(Path('libraries/pt-br'))[1].compile()
 pairs={h.authoring_id:(k,h) for k in inv.skills for h in k.concepts if h.examples}
 old=read('checked') if (S/'checked').exists() else {}
 store.update(old)
 unf=[x['text'] for e,m in items for x in e['lessons'][0]['exercises'] if x['text'] not in store]
 if unf:
  aa=analyze_texts(list(dict.fromkeys(unf)),L,AnalyzerConfig(provider='spacy',model='pt_core_news_sm'))
  old.update({a.text:a.model_dump(mode='json') for a in aa})
  save('checked',old);store.update(old)
 gs={}
 for e,m in items:
  sl=e['id'].split('.')[-1];l=e['lessons'][0]
  skillids=[w for w in l['concepts'] if w in pairs]
  seen=set();prac=set();texts=set()
  for x in l['exercises']:
   s=x['text'];an=x['annotated_text']
   if s in texts:print('duplicate',sl,s)
   texts.add(s)
   prev=len(correct.ops)
   correct.amend(dict(task=e['id']),l,x,'text')
   a=LinguisticAnalysis.model_validate(correct.ops[-1]['analysis'] if len(correct.ops)>prev else store[s])
   a=portuguese_interpretation(a)
   found=set(re.findall(r'\(concept:([^)]+)\)',an))
   for word in skillids:
    k,h=pairs[word]
    ms=match_dependencies(f'concept:{k.key}.{h.key}',h,None,a,None,set(),language=L,lexical_features={})
    if ms:found.add(word);gs.setdefault(word,[]).append(s)
   if x['type']=='presentation':
    missing=set(x['presentation_concepts'])-found
    if missing:print('present',sl,','.join(sorted(missing)),an)
    seen.update(x['presentation_concepts'])
   else:prac.update(found)
  miss=set(l['concepts'])-prac
  if miss:print('practice',sl,','.join(sorted(miss)))
 save('gsc',gs)

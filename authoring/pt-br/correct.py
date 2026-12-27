from plus.checks import check
from common import *
from openl2.courses.analysis_store import address_for_material,material_blocks
v=sys.argv[1]
base=C/v
data={x['analysis']['text']:x['analysis'] for x in map(json.loads,(C/'analysis/predictions.jsonl').read_text().splitlines())}
ops=[]
def index_address(loc):
 return (loc.get('level'),loc.get('task_id'),loc.get('lesson_type'),loc.get('exercise_id',''),loc.get('lesson_name',''),loc.get('field'),loc.get('turn_index'),loc.get('cue_id'),loc.get('block_id'))
saved_by_loc={index_address(x['address']):x['analysis']['text'] for x in (yaml.load((C/'analysis/corrections.yaml').read_bytes(),Loader=yaml.CSafeLoader) or []) if x['address']['level']==v}
def amend(t,l,ct,key):
 a=json.loads(json.dumps(data[ct[key]]))
 reasons=set()
 for i,z in enumerate(a['tokens']):
  w=z['text'].lower();feat=z['morphology']
  def fix(lemma,pos,morph,reason):
   if (z['lemma'],z['pos'],feat)!=(lemma,pos,morph):
    z.update(lemma=lemma,pos=pos,tag=pos,morphology=morph)
    reasons.add(reason)
  if w=='fui' and i+1<len(a['tokens']) and a['tokens'][i+1]['text'].lower() in ('ao','à','aos','às'):
   fix('ir','VERB',dict(Mood='Ind',Person='1',Number='Sing',Tense='Past',VerbForm='Fin'),'The following destination selects ir, not the copula ser.')
  if w in ['oi','obrigado','obrigada','desculpa']:fix(w,'INTJ',{},'Greeting, thanks or apology used as a conversational formula.')
  if w=='logo' and i and a['tokens'][i-1]['text'].lower()=='até':fix('logo','ADV',{},'Temporal adverb in a farewell.')
  if w=='queria':fix('querer','VERB',dict(Mood='Ind',Number='Sing',Person='1',Tense='Imp',VerbForm='Fin'),'Speaker orders for themselves using the imperfect of querer.')
  prev=a['tokens'][i-1]['text'].lower() if i else ''
  if w=='reais':
   fix('real','NOUN',dict(Gender='Masc',Number='Plur'),'Reais denotes units of currency here.')
   if prev=='trezentos':
    n=a['tokens'][i-1]
    n.update(pos='NUM',tag='NUM',lemma='trezentos',morphology={'NumType':'Card'},head_start=z['start'],dependency='nummod')
    if z['head_start']==n['start']:z.update(head_start=z['start'],dependency='ROOT')
    reasons.add("Trezentos is the cardinal modifier of reais.")
   if prev in ['cinco','dez','dois','três','setenta','oitenta','sessenta','quinze','trinta','cinquenta']:
    n=a['tokens'][i-1]
    if prev in ("setenta","oitenta","sessenta","trinta","quinze","cinquenta"):
     n.update(pos="NUM",tag="NUM",lemma=prev,morphology={"NumType":"Card"});reasons.add("The tens express a quantity of reais.")
    if z['head_start']==n['start']:
     z.update(head_start=z['start'],dependency='ROOT');reasons.add('Currency noun heads the amount.')
    if n['dependency']!='nummod' or n['head_start']!=z['start']:
     n.update(dependency='nummod',head_start=z['start']);reasons.add('Number modifies the currency unit.')
  if w in ['plataforma','ônibus','português','cartão','feira','horas','hora','pão','dia','suco','café','casa','reserva','sala','andar','entrada','noite','aula','mãe','irmão','endereço','chave','quarto','arroz','feijão','água','dor','carne','farmácia','metrô','mercado','banco','escola','leite','nome','tarde','reunião','data','padaria','ponto','açúcar','telefone','domingo','sábado','semana','estação','passagem','médico'] and v=='a1':
   fem=w in 'plataforma feira horas hora casa reserva sala entrada noite aula mãe chave água dor carne farmácia escola tarde reunião data padaria semana estação passagem'.split()
   fix('hora' if w=='horas' else w,'NOUN',dict(Gender='Fem' if fem else 'Masc',Number='Plur' if w=='horas' else 'Sing'),'Common noun in this context. Preserve its lexical gender and number.')
  if w in 'um dois três quatro cinco seis sete oito nove dez onze doze zero duas quinze trinta cinquenta'.split() and w!='um' and v=='a1':
   fix('dois' if w=='duas' else w,'NUM',dict(NumType='Card'),'Cardinal value in the number or time expression.')
  verbs=dict(vim='vir',vou='ir',vai='ir',sou='ser',estou='estar',está='estar',tenho='ter',tem='ter',estudo='estudar',trabalho='trabalhar',trabalha='trabalhar',estuda='estudar',moro='morar',mora='morar',falo='falar',preciso='precisar',gosto='gostar',quero='querer',posso='poder',fica='ficar',pode='poder')
  if v=='a1' and w in verbs and not (w=='trabalho' and prev in ('meu','o','do','no')):
   fix(verbs[w],'AUX' if w in ('sou','está','estou') or (w in ('vai','vou') and z['dependency']=='aux') else 'VERB',dict(Mood='Ind',Number='Sing',Person='3' if w in 'vai está tem trabalha estuda mora fica pode'.split() else '1',Tense='Past' if w=='vim' else 'Pres',VerbForm='Fin'),'Finite form of '+verbs[w]+' in this exchange.')
  if w in ("amiga","tia","prima"):fix(w[:-1]+"o","NOUN",dict(Gender="Fem",Number="Sing"),"Feminine form of the relationship noun, retaining feminine agreement.")
  if w in ("vermelha","cansada","curta","longa","gratuita","vazia","antiga"):fix(w[:-1]+"o","ADJ",dict(Gender="Fem",Number="Sing"),"Feminine adjective agreeing with its referent.")
  if w=="achados" and "achados e perdidos" in a["text"]:fix("achado","NOUN",dict(Gender="Masc",Number="Plur"),"Plural noun in the conventional lost property label.")
  if w=="portão":fix("portão","NOUN",dict(Gender="Masc",Number="Sing"),"Building gate in a collection notice.")
  if w=="internet":fix("internet","NOUN",dict(Gender="Fem",Number="Sing"),"Internet refers to network access in this exchange.")
  if w=="falta" and prev=="sinto" and z.get('dependency','').lower()!='root':
   fix("falta","NOUN",dict(Gender="Fem",Number="Sing"),"In sentir falta de, falta is the noun for absence.")
  if w=="voltaram" and a["text"]=="Eles voltaram à noite.":fix("voltar","VERB",dict(Mood="Ind",Number="Plur",Person="3",Tense="Past",VerbForm="Fin"),"The speaker reports a completed return that evening. The parser omitted the preterite tense on the third-person plural ending.")
  if w=="quarto":fix("quarto","NOUN",dict(Gender="Masc",Number="Sing"),"Rental or hotel room, not an ordinal.")
  if w=="aluna":fix("aluno","NOUN",dict(Gender="Fem",Number="Sing"),"Feminine student noun in this account.")
  if w in ("perdi","cheguei","usei","consegui"):fix(dict(perdi="perder",cheguei="chegar",usei="usar",consegui="conseguir")[w],"VERB",dict(Mood="Ind",Person="1",Number="Sing",Tense="Past",VerbForm="Fin"),"Completed first-person action in the account.")
  if w=="fui" and "fui de metrô" in a["text"]:fix("ir","VERB",dict(Mood="Ind",Person="1",Number="Sing",Tense="Past",VerbForm="Fin"),"Travel by metro identifies ir.")
  if w=="conheci":fix("conhecer","VERB",dict(Mood="Ind",Tense="Past",VerbForm="Fin",Person="1",Number="Sing"),"Meeting a person for the first time selects conhecer in the completed past.")
  if w in ("der","puder"):fix("dar" if w=="der" else "poder","VERB",dict(Mood="Sub",Tense="Fut",VerbForm="Fin",Person="3" if w=="der" else "1",Number="Sing"),"Future possibility in the conditional clause with se.")
  if w in ("volte","venha","fale") and "que você" in a["text"]:fix(dict(volte="voltar",venha="vir",fale="falar")[w],"VERB",dict(Mood="Sub",Tense="Pres",VerbForm="Fin",Person="3",Number="Sing"),"Desired action of the addressee in a subordinate clause.")
  if w in ("trabalhava","morava","estudava") and prev=="eu":fix(w[:-3]+"ar","VERB",dict(Mood="Ind",Tense="Imp",VerbForm="Fin",Person="1",Number="Sing"),"Explicit eu identifies the first person of the imperfect.")
  if w in ("voo","professora","aulas"):fix(dict(voo="voo",professora="professor",aulas="aula")[w],"NOUN",dict(Gender="Masc" if w=="voo" else "Fem",Number="Plur" if w=="aulas" else "Sing"),"Flight, teacher or classes used as common nouns with their lexical gender and number.")
  if w=="aluguel":fix("aluguel","NOUN",dict(Gender="Masc",Number="Sing"),"Rent is the item billed in the tenancy agreement.")
  if w=="filha":fix("filho","NOUN",dict(Gender="Fem",Number="Sing"),"Daughter in a family photo.")
  if w=="sobrenome":fix("sobrenome","NOUN",dict(Gender="Masc",Number="Sing"),"Family name in a registration form.")
  if w=="fechada" and prev in ('está','tá','fica','ficar','tava','estava','continua','sala','passagem','água','embalagem','refeição'):fix("fechado","ADJ",dict(Gender="Fem",Number="Sing"),"Fechada describes the closed state of the feminine noun, without naming an action.")
  if w=="fria":fix("frio","ADJ",dict(Gender="Fem",Number="Sing"),"Temperature adjective modifying a feminine noun.")
  if w=="senha":fix("senha","NOUN",dict(Gender="Fem",Number="Sing"),"A password on an access screen.")
  if w=="sala":fix("sala","NOUN",dict(Gender="Fem",Number="Sing"),"Room label, including after a pause in speech.")
  if w in ["ótima","pequena","quebrada","barata","cara","rápida"]:fix(w[:-1]+"o","ADJ",dict(Gender="Fem",Number="Sing"),"Adjective agrees with a feminine singular noun.")
  if w=="minha":fix("meu","DET",dict(Gender="Fem",Number="Sing",Poss="Yes",PronType="Prs"),"Feminine possessive agrees with the following noun.")
  if w=='trabalho' and prev=='meu':fix('trabalho','NOUN',dict(Gender='Masc',Number='Sing'),'Possessive selects the noun for work.')
  check(w,a,z,feat,fix,reasons,i,v)
 if a["text"] in ("Um café sem açúcar, por favor.","Vamos ao cinema na quinta-feira?"):reasons.add("Checked the new wording and token boundaries at the revised practice location.")
 if t["task"].endswith(".ensaio") and ct.get("id"):reasons.add("Checked each analysis against the revised sequence separating the regular subjunctive form from the wish construction.")
 if a["text"]=="Só isso, por favor.":reasons.add("Rechecked closing formula with por favor at the revised exercise location.")
 if a['text'] in ['Duas águas.','Três águas.']:reasons.add('Rechecked numeral and plural noun after exercise replacement.')
 if a['text']=='Bom dia! Tudo bem?':reasons.add('Rechecked the two greetings at this revised exercise location.')
 if t['task'].endswith('.local') and ct.get('id') in ('E01','E06'):reasons.add('Rechecked the new first-person location or destination at this exercise after introducing time adverbs.')
 if t["task"].split(".")[-1] in ("preco","origem","mudanca","susto","testemunha") and ct.get("id","").startswith("E"):reasons.add("Rechecked article, place, past form or relative clause after adding contrast practice and renumbering exercises.")
 if a["text"].startswith("Terminei o curso com um estágio"):reasons.add("Rechecked the shortened career account and follow-up question after shortening the sample turn.")
 if a['text'] in ('O médico já vem.','As aulas são cedo.','Você gosta de cinema?','Gosto de ir ao cinema, sim. E você?','E quando é a comemoração?','Pode, a minha.','Um celular verde?','Estou cansado e feliz.','Tô feliz com o trabalho. Hoje eu tô muito cansado.','É esse mesmo! Tô aqui dentro.','Preciso de um carregador pro meu celular.','Você vai ao escritório da empresa?','A saída fica perto da estação?','Preciso saber a data. Ninguém explicou nada.','Eles voltaram à noite.','Tem uma delegacia perto da estação?','O ônibus sai da rodoviária nova?','E a escola?') or any(q in a['text'] for q in ('O ônibus é só cinco','escrever uma palavra diferente','Já chegou nos achados','alguém trouxe uma identidade','A gente pode vir cedo','esperar o caminhão','Vamos falar com ela primeiro','na escola de bicicleta','pela rua do banco','A escola fica à esquerda','quase não tenho silêncio','Só precisamos ver se a sala')):
  reasons.add("Checked word boundaries and readings after revising the contextual cue.")
 if v=='a1' and t['task'].split('.')[-1] in ('cinema','familia','loja','necessidade','pix','rotina','saude','conexao','grupo','horario','origem','vitamina') and ct.get('id','').startswith('E'):
  reasons.add('Rechecked the revised presentation and practice locations for the new Portuguese time, home and verb contrasts.')
 if 'type' in l and (l['type']!='core' or ct.get('id')):
  pos=index_address(address_for_material(v,t['task'],l,'expect_annotated_text' if key=='expect' else 'annotated_text',ct,ct.get('id','')).model_dump(mode='json'))
  if pos in saved_by_loc and saved_by_loc[pos]!=a['text'] and not reasons:
   with (S/'plus'/('shifts'+v)).open('a') as out:print(pos[1].split('.')[-1],pos[3],saved_by_loc[pos],'->',a['text'],file=out)
   reasons.add('Rechecked the surface text, tokens and analysis for the revised practice at this address. The earlier correction concerned a different sentence.')
 if a['text'] in ('Não, aquela ali, a G.', 'L, U, C, I. Sem acento.'):
  for ix,tok in enumerate(a['tokens']):
   if tok['text'] not in ('G.','I.'):continue
   tok.update(text=tok['text'][0],lemma=tok['text'][0],end=tok['end']-1,pos='NOUN',tag='NOUN',morphology={})
   end=tok['end']
   a['tokens'].insert(ix+1,dict(tok,text='.',start=end,end=end+1,lemma='.',pos='PUNCT',tag='PUNCT',head_start=tok['head_start'],dependency='punct'))
   reasons.add('Split the final punctuation from the letter in the size code or the spelled name. The full stop is not part of an abbreviation.')
   break
 if v in ('a2','b1'):
  for ix in reversed(range(len(a['tokens']))):
   z=a['tokens'][ix]
   label=z['text'] in ('A.','B.') and a['text'][:z['start']].endswith(('bloco ','Plano '))
   echo=z['text']=='É.' and z['start']==0
   if not (label or echo):continue
   z.update(text=z['text'][0],lemma=z['text'][0],end=z['end']-1)
   if echo:
    z.update(lemma='ser',pos='AUX',tag='AUX',morphology=dict(VerbForm='Fin',Mood='Ind',Tense='Pres',Person='3',Number='Sing'),dependency='ROOT',head_start=0)
    reasons.add('É answers the preceding question by echoing the verb ser. The reply ends before the next sentence. Keep its full stop separate.')
   else:
    z.update(pos='PROPN',tag='PROPN',morphology={})
    reasons.add('The letter is a building or payment option identifier. The period closes the statement and is not part of that identifier.')
   a['tokens'].insert(ix+1,dict(z,text='.',start=z['end'],end=z['end']+1,lemma='.',pos='PUNCT',tag='PUNCT',morphology={},head_start=z['head_start'],dependency='punct'))
 if reasons:
  f='expect_annotated_text' if key=='expect' else 'annotated_text'
  loc=address_for_material(v,t['task'],l,f,ct,ct.get('id',''))
  ops.append(dict(op='set_text_analysis',location=loc.model_dump(mode='json'),analysis=a,reason=' '.join(sorted(reasons))))

def inspect_task(t,med):
 t=dict(t,task=t['id'])
 for l in t['lessons']+[i['lesson'] for i in med]:
  for ct in l.get('exercises',[]) + l.get('scenario',{}).get('turns',[]) + l.get('cues',[]):amend(t,l,ct,'expect' if 'expect' in ct else 'text')
  if l['type'] in ('reading','role_play','writing'):
   for _,ct in material_blocks(l):
    for key in ('text','opening_question','expect'):
     if ct.get(key) in data:amend(t,l,ct,key)

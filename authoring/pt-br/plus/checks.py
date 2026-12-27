import re
from nomes import proper
def check(w,a,z,feat,fix,reasons,i,v):
 s=a['text']
 if proper(s,z['start'],z['end']):
  if z['pos']!='PROPN':fix(z['text'],'PROPN',dict(Number='Plur' if z['text'] in ('Flores','Estrelas','Azuis') else 'Sing'),'In this passage '+z['text']+' is used as a name or the identifying part of a proper name. Its ordinary lexical meaning is not being asserted.')
  return
 if w=='dona' and i+1<len(a['tokens']) and a['tokens'][i+1]['text'].lower() in ('rosa','rita','lucia','lúcia','ana','iolanda','celina','vera'):
  fix('dona','NOUN',dict(Gender='Fem',Number='Sing'),'Dona before the given name is a form of respectful address or reference. Ownership is not being discussed.')
  return
 if w=='devo' and s.startswith('Devo escrever meu sobrenome'):fix('dever','VERB',dict(Mood='Ind',Number='Sing',Person='1',Tense='Pres',VerbForm='Fin'),'The speaker asks what to write on the form. Devo is the first-person singular present of dever followed by an infinitive.')
 if w=='menina' and v!='a1' and z['pos']=='NOUN':fix('menino','NOUN',dict(Gender='Fem',Number='Sing'),'The girl in the photo is expressed by the feminine singular form menina of the paired noun menino. Preserve the feminine agreement.')
 if w in ('dói','doem') and v in ('a1','a2'):
  fix('doer','VERB',dict(Mood='Ind',Number='Sing' if w=='dói' else 'Plur',Person='3',Tense='Pres',VerbForm='Fin'),'Dói or doem reports that the named or indicated part hurts. The verb agrees with the number of body parts.')
 if w in ('veio','vieram') and v in ('a1','a2','b1'):
  fix('vir','VERB',dict(Mood='Ind',Number='Sing' if w=='veio' else 'Plur',Person='3',Tense='Past',VerbForm='Fin'),'The person or group came to a place. Veio and vieram are the completed past of vir in these accounts.')
 # Confirmed finite forms and noun readings in these contexts
 if v=='a1':
  if w in ('abrem','abre','recebe','recebo','assisto','assistimos','comemos','bebemos','comem','trabalhamos','estudamos','moramos','vem','venho','vão','vamos','têm','temos','somos','estamos','estão','são','gosta','precisa','quer','aprendem') and not(w=='são' and 'São Paulo' in s):
   if w in ('trabalhamos','moramos','estudamos') and 'ontem' in s: return
   lem=dict(abrem='abrir',abre='abrir',recebe='receber',recebo='receber',assistimos='assistir',assisto='assistir',comemos='comer',bebemos='beber',comem='comer',trabalhamos='trabalhar',estudamos='estudar',moramos='morar',vem='vir',venho='vir',vão='ir',vamos='ir',têm='ter',temos='ter',somos='ser',estamos='estar',estão='estar',são='ser',gosta='gostar',precisa='precisar',quer='querer',aprendem='aprender')[w]
   p='1' if w.endswith('mos') or w in ('recebo','assisto','venho') else '3'
   n='Plur' if w.endswith(('mos','em','ão')) and w!='vem' or w=='têm' else 'Sing'
   if w!='vamos' or not (s.strip().endswith('?') or s.strip().startswith('Vamos')):
    fix(lem,'AUX' if lem in ('ser','estar') or z['dependency']=='aux' else 'VERB',dict(Mood='Ind',Number=n,Person=p,Tense='Pres',VerbForm='Fin'),'Present form of '+lem+' in a description of a routine, state or current intention. Check person and agreement with the speaker or subject.')
  noun={
   'supermercado':'M','laranja':'F','limão':'M','mamão':'M','trem':'M','pizza':'F','sorvete':'M','estudantes':'MP','motos':'FP','sacolas':'FP','sacola':'F','grupo':'M','garagem':'F','presentes':'MP','hotéis':'MP','hóspedes':'MP','caixa':'F','bebê':'M','casal':'M','chocolate':'M','correio':'M','pousada':'F','região':'F','estrada':'F','agência':'F','capital':'F','veículos':'MP','ônibus':'M',
  }
  if w in noun:
   lem={'estudantes':'estudante','motos':'moto','sacolas':'sacola','presentes':'presente','hotéis':'hotel','hóspedes':'hóspede','veículos':'veículo'}.get(w,w)
   fix(lem,'NOUN',dict(Gender='Fem' if 'F' in noun[w] else 'Masc',Number='Plur' if 'P' in noun[w] else 'Sing'),'Common noun denoting the person, place or object in the exchange, with agreement checked in context.')
  if w=='ajuda' and 'de ajuda' in s:
   fix('ajuda','NOUN',dict(Gender='Fem',Number='Sing'),'Ajuda refers to the support needed after precisar de.')
  if w=='cadernos' and s=='Dois cadernos pretos.':
   fix('caderno','NOUN',dict(Gender='Masc',Number='Plur'),'The notebooks are the head noun. The color describes them.')
   z.update(dependency='ROOT',head_start=z['start'])
   a['tokens'][0].update(dependency='nummod',head_start=z['start'])
   a['tokens'][2].update(dependency='amod',head_start=z['start'])
   reasons.add('Dois gives the number of cadernos. Pretos modifies cadernos and both words agree in the plural.')
  if w=='pretos' and s=='Dois cadernos pretos.':
   fix('preto','ADJ',dict(Gender='Masc',Number='Plur'),'Color adjective modifies notebooks and agrees in the plural.')
  if w in ['americana','brasileira','tranquila','branca','baixa','preta','amarela','bonita','simpática','alta','casada','solteira']:
   fix(w[:-1]+'o','ADJ',dict(Gender='Fem',Number='Sing'),'Feminine adjective agrees with the person, location or object described.')
  if w in ['cozinheira','vendedora','enfermeira','funcionária','gata','menina','namorada']:
   fix('vendedor' if w=='vendedora' else w[:-1]+'o','NOUN',dict(Gender='Fem',Number='Sing'),'Feminine form of the occupation, relationship or common noun in this context.')
  if w in ('tô','tá') and not (w=='tá' and (i+1==len(a['tokens']) or a['tokens'][i+1]['text'] in (',','!','.','?'))):
   fix('estar','AUX' if z['dependency'] in ('aux','cop') else 'VERB',dict(Mood='Ind',Number='Sing',Person='1' if w=='tô' else '3',Tense='Pres',VerbForm='Fin'),'Everyday spoken reduction of estar carrying a present state or location.')
  if w=='torce' and 'time' in s:
   fix('torcer','VERB',dict(Mood='Ind',Number='Sing',Person='3',Tense='Pres',VerbForm='Fin'),'Torcer para selects the team supported by the addressee.')
  if w in ('ajudo','mostro','precisamos','levamos','digo','diz','dou','dá','leio','lê','vejo','vê','faço','faz','tomo','toma','sei','sabe','custa','custam'):
   lem=dict(ajudo='ajudar',mostro='mostrar',precisamos='precisar',levamos='levar',digo='dizer',diz='dizer',dou='dar',dá='dar',leio='ler',lê='ler',vejo='ver',vê='ver',faço='fazer',faz='fazer',tomo='tomar',toma='tomar',sei='saber',sabe='saber',custa='custar',custam='custar')[w]
   fix(lem,'VERB',dict(Mood='Ind',Number='Plur' if w.endswith('mos') or w=='custam' else 'Sing',Person='1' if w.endswith(('o','mos')) or w in ('dou','sei') else '3',Tense='Pres',VerbForm='Fin'),'Checked the present form of '+lem+' against the subject in this question or statement.')

 if w=='novo' and i and a['tokens'][i-1]['text'].lower()=='de':
  fix('novo','ADJ',dict(Gender='Masc',Number='Sing'),'De novo marks repetition. Novo here is part of an adverbial phrase, not a noun specifying a type of name.')
 if w=='pra':
  fix('para','SCONJ' if z['dependency']=='mark' else 'ADP',{},'Pra is the spoken reduction of para in this utterance. Use the full preposition as lemma and mark a clause link where applicable.')
 if w=='para' and ('ônibus para perto' in s or s.startswith('Para, sim')):
  fix('parar','VERB',dict(Mood='Ind',Tense='Pres',Person='3',Number='Sing',VerbForm='Fin'),'The bus stops near the meeting point. Para is a finite form of parar, not a preposition.')
 if w.endswith('h') and w[:-1].isdigit():
  fix(w[:-1],'NUM',dict(NumType='Card'),'The h after a number is an hour on a schedule. The written time supplies a clock reading, not a plural noun.')
  z['like_num']=True
 if v=='a1':
  noun2={'arroba':('arroba','F'),'hóspede':('hóspede','M'),'estado':('estado','M'),'namorado':('namorado','M'),'centavos':('centavo','MP'),'irmãs':('irmã','FP'),'maçãs':('maçã','FP'),'ovos':('ovo','MP'),'cadernos':('caderno','MP'),'meias':('meia','FP'),'moedas':('moeda','FP'),'casacos':('casaco','MP'),'hotéis':('hotel','MP'),'prova':('prova','F'),'temporada':('temporada','F'),'praticante':('praticante','M')}
  if w in noun2:
   lem,n=noun2[w]
   fix(lem,'NOUN',dict(Gender='Fem' if 'F' in n else 'Masc',Number='Plur' if 'P' in n else 'Sing'),'Common noun in the message, with its lexical gender and the number of items in context.')
  if w in ('meus','minhas','seus','suas') and i+1<len(a['tokens']) and a['tokens'][i+1]['text'] not in ('.',',','!','?'):
   fix('meu' if w.startswith('m') else 'seu','DET',dict(Gender='Fem' if w.endswith('as') else 'Masc',Number='Plur',Poss='Yes',PronType='Prs'),'Possessive before a plural noun agrees with what is possessed.')
  if w=='toda':fix('todo','DET',dict(Gender='Fem',Number='Sing',PronType='Tot'),'Cada semana, as in toda semana. Feminine determiner with the following noun.')
  if w in ('aquela','esta') and z['text']!='ESTA':
   fix('aquele' if w=='aquela' else 'este','DET' if z['dependency']=='det' else 'PRON',dict(Gender='Fem',Number='Sing',PronType='Dem'),'Feminine demonstrative referring to a specific option or period.')
  if w=='quantas' and i+1<len(a['tokens']):
   fix('quanto','DET',dict(Gender='Fem',Number='Plur',PronType='Int'),'The question asks for the number of items with a feminine plural noun.')
  if w in ('juntos','juntas','boa','seca','seco','úmida','úmido','aberta','amarelas','azuis','brancos','pronta','pronto','último','última'):
   adj={'juntos':'junto','juntas':'junto','boa':'bom','aberta':'aberto','amarelas':'amarelo','azuis':'azul','brancos':'branco'}.get(w,w.rstrip('a')+'o' if w.endswith('a') else w)
   gender='Fem' if w.endswith(('a','as')) or w=='azuis' and not ('casacos' in s.lower() and 'meias' not in s.lower()) else 'Masc'
   fix(adj,'ADJ',dict(Gender=gender,Number='Plur' if w.endswith('s') else 'Sing'),'Adjective agrees with its referent in this description. This is a property or position in a sequence.')
  if w in ('pratico','pratica','saio','sai','ligo','volto','começa','termina','espero') and not (w=='pratica' and 'prática' in s.lower()):
   lem={'pratico':'praticar','pratica':'praticar','saio':'sair','sai':'sair','ligo':'ligar','volto':'voltar','começa':'começar','termina':'terminar','espero':'esperar'}[w]
   fix(lem,'VERB',dict(VerbForm='Fin',Tense='Pres',Mood='Ind',Number='Sing',Person='1' if w.endswith('o') else '3'),'Present tense of '+lem+' agrees with the speaker, addressee or scheduled event.')
  if w in ('dezesseis','dezessete','dezoito','dezenove','treze','catorze','quarenta','cinquenta','sessenta','setenta','oitenta','noventa','cem') and w!='cem' or w=='cem' and 'reais' in s.lower():
   fix(w,'NUM',dict(NumType='Card'),'Cardinal number in an age, time, date or price. Keep its invariant written form.')
   if i+1 < len(a['tokens']) and a['tokens'][i+1]['text'].lower() in ('reais','horas'):
    nxt=a['tokens'][i+1]
    if nxt['head_start']==z['start']:
     nxt.update(head_start=z['head_start'] if z['head_start']!=z['start'] else nxt['start'],dependency=z['dependency'] if z['head_start']!=z['start'] else 'ROOT')
    if z['head_start']!=nxt['start'] or z['dependency']!='nummod':
     z.update(head_start=nxt['start'],dependency='nummod')
     reasons.add('Link the numeral to its explicit unit of time or currency.')
 if v=='a1':
  if w=='quantos':
   fix('quanto','DET',dict(Gender='Masc',Number='Plur',PronType='Int'),'Quantos asks how many and agrees with the following masculine plural noun anos.')
  if w=='saídas' and '16h' in s:fix('saída','NOUN',dict(Gender='Fem',Number='Plur'),'The board lists bus departures, a plural heading.')
  if w in ('8h15','17h30') and 'Loja do Centro' in s:
   fix(w,'NUM',dict(NumType='Card'),'The numerals give opening or closing times in compact 24-hour notation.')
  if w=='segunda' and 'Loja do Centro' in s:
   fix('segunda-feira','NOUN',dict(Gender='Fem',Number='Sing'),'Segunda in the hours notice is short for segunda-feira.')
  if w=='amarelas' and 'Casaco azul e meias amarelas' in s:
   z.update(dependency='amod',head_start=a['tokens'][i-1]['start'])
   reasons.add('The yellow items are the socks. Amarelas modifies the feminine plural meias.')
  if s=='E os três cadernos brancos?':
   if w=='cadernos':
    fix('caderno','NOUN',dict(Gender='Masc',Number='Plur'),'Cadernos is the head of the standalone question about three white notebooks.')
    z.update(dependency='ROOT',head_start=z['start'])
    reasons.add('Cadernos heads the elliptical question. The number and the color modify it.')
   if w in ('e','os','três','brancos','?'):
    z.update(dependency={'e':'cc','os':'det','três':'nummod','brancos':'amod','?':'punct'}[w],head_start=s.index('cadernos'))
  if w=='juntos' and s=='Nós assistimos ao jogo juntos.':
   z.update(dependency='advmod',head_start=s.index('assistimos'))
   reasons.add('Juntos qualifies the people watching together and modifies the action assistimos, not the game.')
  if w=='tá' and s.lower() in ('tá bom!','tá bom.','tá!','tá.','tá, dois sucos.'):
   fix('tá','INTJ',{},'Tá used to acknowledge or accept an offer, distinct from the copula in a statement about a person or object.')
  if w=='lotada' and 'Turma da noite lotada.' in s:
   fix('lotado','ADJ',dict(Gender='Fem',Number='Sing'),'Lotada describes the full evening class on a notice. It is the status of the turma, parallel to disponível.')
 if v in ('a2','b1'):
  tokens=a['tokens']
  prev=tokens[i-1]['text'].lower() if i else ''
  following=tokens[i+1]['text'].lower() if i+1<len(tokens) else ''
  def finite(lemma,p,n,tense,note,pos='VERB',mood='Ind'):
   fix(lemma,pos,dict(Mood=mood,Number='Sing' if n==1 else 'Plur',Person=str(p),Tense=tense,VerbForm='Fin'),note)
  past1=dict(aprendi='aprender',entendi='entender',estudei='estudar',trabalhei='trabalhar',imprimi='imprimir',voltei='voltar',fiquei='ficar',vi='ver',fiz='fazer',viajei='viajar',terminei='terminar',doei='doar',revisei='revisar',recebi='receber',organizei='organizar',mandei='mandar',entreguei='entregar',cheguei='chegar',comecei='começar',precisei='precisar',parei='parar',continuei='continuar',vendi='vender',tive='ter',medi='medir',liguei='ligar')
  if w in past1:
   finite(past1[w],1,1,'Past','Completed action by the speaker. The first-person form '+w+' is from '+past1[w]+'.')
  if w in ('foi','fomos','foram','fui'):
   n=2 if w in ('foram','fomos') else 1
   p=1 if w in ('fui','fomos') else 3
   if following in ('ao','à','aos','às') and not any(h in s.lower() for h in ('foi às','foi à noite','foi à tarde','foi ao todo')) or following in ('pro','pra','para') and 'foi para' not in s.lower():
    finite('ir',p,n,'Past','The destination in this travel account selects the completed past of ir.')
   if following in ('professor','professora','aluno','aluna','colega','difícil','fácil','ótimo','boa','bom','ótima','rápida','ótimas','importante','incrível','uma','um') and not following=='um' and 'um dia' not in s.lower():
    finite('ser',p,n,'Past','A former role or evaluation identifies ser in this account.','AUX' if z['dependency']=='cop' else 'VERB')
  pastpl=dict(imprimimos='imprimir',repartimos='repartir',escrevemos='escrever',recebemos='receber',voltamos='voltar',trabalhamos='trabalhar',estudamos='estudar',pedimos='pedir',aprendemos='aprender',viajamos='viajar',organizamos='organizar',entregamos='entregar',desenhamos='desenhar')
  if w in pastpl and 'ontem' in s.lower():
   finite(pastpl[w],1,2,'Past','Ontem locates the action in a completed period. This nós form also has a present reading without that time clue.')
  if w=='vendiam':finite('vender',3,2,'Imp','The plural group used to sell coffee or books as a routine.')
  if w in ('consigo','consegue','conseguem') and prev not in ('com','foi','fez','leva','levar'):
   finite('conseguir',1 if w=='consigo' else 3,2 if w=='conseguem' else 1,'Pres','An ability expressed by conseguir with an infinitive. Consigo here is a verb.')
  if w in ('sinto','sente') and prev in ('me','se'):
   finite('sentir',1 if w=='sinto' else 3,1,'Pres','The pronominal form describes how a person feels.')
   if tokens[i-1]['dependency']!='expl':
    tokens[i-1].update(dependency='expl',head_start=z['start'])
    reasons.add('The clitic marks the pronominal reading of sentir-se, distinct from receiving an object.')
  if w=='tosse':fix('tosse','NOUN',dict(Gender='Fem',Number='Sing'),'Tosse is the feminine noun for a cough in this symptom description.')
  if w=='faz' and following in ('dois','três','quatro','cinco','um','uma','seis'):
   finite('fazer',3,1,'Pres','Impersonal fazer expresses elapsed time in the singular.')
  if w=='trabalho' and prev=='eu':finite('trabalhar',1,1,'Pres','Eu as subject before trabalho identifies a present activity.')
  if w in ('estava','era','tinha','ia') and prev in ('eu','ele','ela','você'):
   finite(dict(estava='estar',era='ser',tinha='ter',ia='ir')[w],1 if prev=='eu' else 3,1,'Imp','The stated subject disambiguates the singular imperfect form.', 'AUX' if z['dependency'] in ('aux','cop') else 'VERB')
  if w=='caiu':finite('cair',3,1,'Past','The call dropped.' if 'ligação' in s.lower() else 'A single person fell in this completed event.')
  if w=='veio' and z['pos']!='VERB':finite('vir',3,1,'Past','The person came to a place on this occasion.')
  if w=='meses':fix('mês','NOUN',dict(Gender='Masc',Number='Plur'),'Time unit with the plural form meses.')
  if w=='repartimos' and s=='Ontem nós repartimos o trabalho.':reasons.add('Repartimos relates to the completed division of work yesterday.')

  if w in ('saí','saíram'):
   finite('sair',1 if w=='saí' else 3,1 if w=='saí' else 2,'Past','The subject left a place. The accent marks a separate stressed i in the completed form of sair.')
  if w in ('siga','vire','desça','entre','pegue','vá','atravesse') and (i==0 or prev in ('não',',','e','.',':','?','!')) and not (w=='entre' and following in ('o','a','os','as','dois','duas','um','uma')):
   finite(dict(siga='seguir',vire='virar',desça='descer',entre='entrar',pegue='pegar',vá='ir',atravesse='atravessar')[w],3,1,'Pres','The speaker addresses one person directly with an instruction. This is the imperative for você.',mood='Imp')
  # Verified concordance, ordinal forms and plural heads in the route and classroom tasks.
  if w in ('meus','minhas','nossos','nossas','seus','suas') and following not in ('','.','?',',','!') and prev!='são':
   head=tokens[i+1]
   if head['pos'] in ('NOUN','PROPN') or following in ('colegas','pais','amigos','amigas','irmãos','irmãs','salas','joelhos','primos','livros'):
    fix('nosso' if w.startswith('nos') else 'seu' if w.startswith('s') else 'meu','DET',dict(Gender='Fem' if w.endswith('as') else 'Masc',Number='Plur',Poss='Yes',PronType='Prs'),'Prenominal possessive agrees with the following plural noun. The form describes possession, not a count.')
    if z['head_start']!=head['start'] or z['dependency']!='det':
     if head['head_start']==z['start']:head.update(head_start=z['head_start'],dependency=z['dependency'])
     if head['head_start']==z['start']:head.update(head_start=head['start'],dependency='ROOT')
     z.update(head_start=head['start'],dependency='det');reasons.add('The possessive is a dependent of the adjacent noun.')
  if w in ('elas','eles') and following and z['dependency']=='nsubj':
   fix('eles','PRON',dict(Gender='Fem' if w=='elas' else 'Masc',Number='Plur',Person='3',PronType='Prs'),'The subject refers to more than one person. Use the plural pronoun entry eles with feminine elas for the group of women.')
  if w=='boa':fix('bom','ADJ',dict(Gender='Fem',Number='Sing'),'Feminine agreement in a positive description, including boa ideia.')
  if w=='toda' and following in ('a','semana','sexta','terça','quinta','segunda','quarta'):fix('todo','DET',dict(Gender='Fem',Number='Sing',PronType='Tot'),'Toda agrees with the feminine noun to indicate its full extent or recurrence.')
  if w in ('primeira','segunda','terceira') and following in ('vez','viagem','parte','pessoa','saída','data','dose','pergunta','entrada','rua','aula','opção'):
   fix(w[:-1]+'o','ADJ',dict(Gender='Fem',Number='Sing',NumType='Ord'),'Feminine ordinal modifying the following noun, not a day of the week or a preposition.')
   n=tokens[i+1]
   if z['dependency'] in ('case','fixed') and z['head_start']==n['start']:
    z.update(dependency='amod');reasons.add('Ordinal adjective modifies the following noun.')
  if w=='preta' and prev in ('a','uma'):fix('preto','ADJ',dict(Gender='Fem',Number='Sing'),'The color identifies an understood feminine item in the conversation.')
  nouns={'comprimido':('comprimido','M'),'comprimidos':('comprimido','M'),'cartelas':('cartela','F'),'pedestres':('pedestre','M'),'quarteirão':('quarteirão','M'),'quarteirões':('quarteirão','M'),'faróis':('farol','M'),'horas':('hora','F'),'semestres':('semestre','M'),'colegas':('colega','M'),'obras':('obra','F'),'enfermeira':('enfermeiro','F'),'farmacêutica':('farmacêutico','F'),'passageiros':('passageiro','M'),'passageira':('passageiro','F'),'passageiras':('passageiro','F')}
  if w in nouns and not(w=='horas' and prev in ('que','quantas') and z['lemma']=='hora' and z['pos']=='NOUN') and not (w=='colegas' and prev in ('as','umas','minhas','nossas','suas')):
   l,g=nouns[w]
   fix(l,'NOUN',dict(Gender='Fem' if g=='F' else 'Masc',Number='Plur' if w.endswith('s') else 'Sing'),'This is a common noun in the phrase. The citation lemma is '+l+' and its number and gender reflect the surrounding words.')
  if w=='chegada' and z['pos']=='VERB':fix('chegada','NOUN',dict(Gender='Fem',Number='Sing'),'Chegada is the listed arrival time in the timetable.')
  if w=='quantos' and following in ('comprimidos','quarteirões','dias','alunos','exercícios','minutos','anos','meses','reais','lugares','passageiros','quilômetros','livros'):
   fix('quanto','DET',dict(Number='Plur',Gender='Masc',PronType='Int'),'Quantos is the interrogative determiner of a masculine plural noun.')
   n=tokens[i+1]
   if z['head_start']!=n['start'] or z['dependency']!='det':
    if n['head_start']==z['start']:n.update(head_start=z['head_start'],dependency=z['dependency'])
    if n['head_start']==z['start']:n.update(head_start=n['start'],dependency='ROOT')
    z.update(head_start=n['start'],dependency='det');reasons.add('The quantity question determines the noun that follows.')
  if w=='grava' and prev in ('gente','ele','ela','você'):finite('gravar',3,1,'Pres','A gente grava is present tense. The stem grav- belongs to gravar.')
  if w=='comiam':finite('comer',3,2,'Imp','They habitually ate. This is the third-person plural imperfect of comer.')
  if w in ('fechadas','abertas','fechados','abertos','aberta','acesas','acesos','aceso','acesa','presa','presos','pesada','segura','seguras','seguros','perigosa','direta') and not (w.startswith(('fechad','abert')) and prev in ('ser','sido','sendo','foi','foram','são','é','será','serão','era','eram')) and (prev in ('estão','está','tá','é','são','tinham','já','continua','mais','menos','muito','viajam','faróis','farol','viagem','rua','ainda') or w in ('acesos','aberta','presa','pesada')):
   lemma='aberto' if w.startswith('abert') else w.rstrip('s')[:-1]+'o' if w.rstrip('s').endswith('a') else w.rstrip('s')
   fix(lemma,'ADJ',dict(Gender='Fem' if w.rstrip('s').endswith('a') else 'Masc',Number='Plur' if w.endswith('s') else 'Sing'),'Adjective describes a state or quality. It agrees in number and gender with the thing or person described.')
  if w in ('é','parece') and i==0 and following=='melhor' and z['lemma']!='ser' and w=='é':finite('ser',3,1,'Pres','É melhor introduces a recommendation.',pos='AUX')
  if w=='saía':finite('sair',1 if prev in ('eu','semana') else 3,1,'Imp','Saía names a past routine of leaving.')
  if w=='grátis':fix('grátis','ADJ',{},'The adjective grátis expresses absence of a charge.')

  if w=='primos' and prev=='meus':
   fix('primo','NOUN',dict(Gender='Masc',Number='Plur'),'Primos after meus refers to male cousins or a mixed group of cousins.')
   if z['dependency']=='ccomp':
    z.update(dependency='obj')
    reasons.add('The cousins are the people Rui saw. They form the direct object of vi.')
  if w=='trem' and (prev in ('o','no','do','ao','um','esse','este') or s.startswith('Trem ')):
   fix('trem','NOUN',dict(Gender='Masc',Number='Sing'),'Trem is the train named as one of the travel options.')
  if w=='demorada' and z['lemma']!='demorado':fix('demorado','ADJ',dict(Gender='Fem',Number='Sing'),'The adjective describes how long the trip takes and agrees with the feminine noun.')
  if w=='foram' and s=='Elas foram ao mercado.':
   for token in tokens:
    if token['text'].lower() in ('elas','foram','mercado','.'):
     token.update(head_start=z['start'],dependency={'elas':'nsubj','foram':'ROOT','mercado':'obl','.':'punct'}[token['text'].lower()])
   reasons.add('Foram is the verb of motion. Elas is its subject, and ao mercado indicates the destination.')
  if w=='foram' and s=='Então vocês foram embora juntos?':
   finite('ir',3,2,'Past','In foram embora the group left, so foram is from ir.')
   for token in tokens:
    word=token['text'].lower()
    token.update(head_start=z['start'],dependency={'então':'advmod','vocês':'nsubj','foram':'ROOT','embora':'advmod','juntos':'xcomp','?':'punct'}[word])
    if word=='embora':token.update(lemma='embora',pos='ADV',tag='ADV',morphology={})
   reasons.add('In ir embora, embora is an adverb of departure. Juntos is a secondary predicate describing the plural group vocês.')
  if w in ('tiveram','teve','tivemos'):
   finite('ter',1 if w=='tivemos' else 3,1 if w=='teve' else 2,'Past','This is the completed past of ter, with the subject or situation specified in the account.')
  morepast=dict(comprei='comprar',paguei='pagar',expliquei='explicar',peguei='pegar',almocei='almoçar',dancei='dançar',marquei='marcar',conferi='conferir',esqueci='esquecer',acabei='acabar',escrevi='escrever',perdi='perder',troquei='trocar',ajudei='ajudar',li='ler',usei='usar')
  if w in morepast:
   finite(morepast[w],1,1,'Past','The speaker names a completed action with '+w+', the first-person past of '+morepast[w]+'.')
  if w in ('faltam','falta') and following in ('um','uma','dez','dois','duas','uma','vinte','trinta'):
   finite('faltar',3,2 if w=='faltam' else 1,'Pres','Faltar agrees with the amount still needed or the amount of time left.')
  if w in ('algum','alguns','alguma','algumas','nenhum','nenhuma'):
   if following and following not in ('?',',','!','.'):
    fix('algum' if w.startswith('alg') else 'nenhum','DET',dict(Number='Plur' if w.endswith('s') else 'Sing',Gender='Fem' if w.rstrip('s').endswith('a') else 'Masc',PronType='Ind' if w.startswith('alg') else 'Neg'),'This indefinite or negative determiner agrees with the following noun.')
  if w in ('cento','mil') or w.endswith(('zentos','zentas','centos','centas','inhentos','inhentas')):
   if w in ('cento','mil') or w.startswith(('duzent','trezent','quatrocent','quinhent','seiscent','setecent','oitocent','novecent')):
    fix(w[:-2]+'os' if w.endswith('as') else w,'NUM',dict(NumType='Card'),'A cardinal quantity in an amount, inventory or price. The ending agrees where the numeral has a feminine form.')
 if v in ('a1','a2','b1'):
  tokens=a['tokens']
  prev=tokens[i-1]['text'].lower() if i else ''
  following=tokens[i+1]['text'].lower() if i+1<len(tokens) else ''
  if w=='inteira' and prev in ('tarde','semana','cama','noite','casa','manhã','rua','aula','família'):
   fix('inteiro','ADJ',dict(Gender='Fem',Number='Sing'),'Inteira agrees with the preceding feminine noun and describes its full extent.')
   n=tokens[i-1]
   if s.startswith('A cama inteira não cabe'):
    h=tokens[i+2]
    n.update(head_start=h['start'],dependency='nsubj');h.update(dependency='ROOT',head_start=h['start'])
    for t in tokens[i+3:]:
     if t['head_start']==z['start']:t.update(head_start=h['start'])
    reasons.add('Cabe is the predicate of the complete bed, a cama inteira.')
   z.update(head_start=n['start'],dependency='amod')
   if s=='Ela passou a tarde inteira aqui.':
    t=tokens[i+1];t.update(head_start=tokens[1]['start'],dependency='advmod')
  if w=='conta' and following=='corrente':
   fix('conta','NOUN',dict(Gender='Fem',Number='Sing'),'Conta identifies the bank account in conta corrente.')
  if w=='próximo' and following=='depósito':fix('próximo','ADJ',dict(Gender='Masc',Number='Sing'),'Próximo describes the next deposit.')
  if w=='primeira' and following=='parcela':fix('primeiro','ADJ',dict(Gender='Fem',Number='Sing',NumType='Ord'),'The ordinal identifies the first instalment.')
  if w=='diferentes' and 'senha' in s.lower():fix('diferente','ADJ',dict(Gender='Masc',Number='Plur'),'Different describes the password and code together.')
  if w=='me' and following in ('chamo','levanto','sinto','senti','levantei','divirto','lembro','preocupo') and z['dependency']=='obj':
   z['dependency']='expl';reasons.add('Me belongs to the pronominal verb referring to the speaker. No other person acts on the speaker.')
  if w in ('abro','assisto','divido') and prev=='eu':
   lemma=dict(abro='abrir',assisto='assistir',divido='dividir')[w]
   fix(lemma,'VERB',dict(Mood='Ind',Number='Sing',Person='1',Tense='Pres',VerbForm='Fin'),'The speaker uses the present of '+lemma+' after eu. The first person ends in o.')
  if w in ('tomo','tomamos') and following in ('banho','café','suco','água','chá','remédio'):
   fix('tomar','VERB',dict(Mood='Ind',Number='Sing' if w=='tomo' else 'Plur',Person='1',Tense='Pres',VerbForm='Fin'),'Tomar names a current routine with the first person, singular in tomo and plural in tomamos.')

  if w=='vestido' and prev in ('um','o','aquele','este','esse','do','meu','seu','no'):
   fix('vestido','NOUN',dict(Gender='Masc',Number='Sing'),'Vestido follows a determiner and names a dress, distinct from the participle of vestir.')
  if w in ('camisas','casacos','vestidos','blusas','calças','camisetas') and prev.rstrip('s') in ('esse','essa','este','esta','aquele','aquela','a','o','dua','outra','outro','uma','un','sua','minha','meu','seu'):
   fix(w[:-1],'NOUN',dict(Gender='Fem' if w.endswith('as') else 'Masc',Number='Plur'),'A plural garment noun identified by a preceding determiner.')
  if w=='cerveja' and prev=='quero' and following=='nem':
   z.update(dependency='obj');reasons.add('Cerveja is the direct object of quero. Vinho is the second noun under negation.')
  if w=='meio' and following in ('quilo','litro','copo','metro'):
   fix('meio','ADJ',dict(Gender='Masc',Number='Sing',NumType='Frac'),'Meio is the fraction modifying the adjacent masculine unit.')
   if z['head_start']!=tokens[i+1]['start'] or z['dependency']!='amod':
    n=tokens[i+1]
    if n['head_start']==z['start']:n.update(head_start=z['head_start'],dependency=z['dependency'])
    if n['head_start']==n['start']:n.update(dependency='ROOT')
    z.update(head_start=n['start'],dependency='amod');reasons.add('The fraction modifies the unit of measurement.')
  if w=='meia' and following in ('hora','garrafa','dúzia','colher'):
   fix('meio','ADJ',dict(Gender='Fem',Number='Sing',NumType='Frac'),'Meia is half of a feminine unit.')
   n=tokens[i+1]
   if n['head_start']==z['start']:n.update(head_start=z['head_start'],dependency=z['dependency'])
   if n['head_start']==n['start']:n.update(dependency='ROOT')
   n.update(pos='NOUN',tag='NOUN',lemma=following,morphology={'Gender':'Fem','Number':'Sing'})
   z.update(head_start=n['start'],dependency='amod');reasons.add('The unit is the head noun. The feminine fraction belongs to that unit.')
  if w in ('meio','meia') and prev=='e' and i>1 and tokens[i-2]['text'].lower().rstrip('s') in ('hora','quilo','metro','litro','garrafa'):
   fix('meio','ADJ',dict(Gender='Fem' if w=='meia' else 'Masc',Number='Sing',NumType='Frac'),'After a unit plus e, the fraction agrees with one implied unit.')
  if w in ('começa','termina','acaba') and prev=='horas' and i>1 and tokens[i-2]['text'].lower()=='que':
   fix({'começa':'começar','termina':'terminar','acaba':'acabar'}[w],'VERB',dict(Mood='Ind',Number='Sing',Person='3',Tense='Pres',VerbForm='Fin'),'The schedule question asks about the start or end of a specific event.')
   if tokens[i-1]['head_start']==z['start'] and tokens[i-1]['dependency']=='nsubj':
    tokens[i-1]['dependency']='obl'
    for n in tokens[i+1:]:
     if n['head_start']==z['start'] and n['dependency']=='obj':n.update(dependency='nsubj')
    reasons.add('Que horas is the time expression. The event after the verb is its subject.')

  if w in ('advogado','advogada','engenheira','secretária','moça','neta') and v=='a1':
   lemma=dict(advogado='advogado',advogada='advogado',engenheira='engenheiro',secretária='secretário',moça='moço',neta='neto')[w]
   fix(lemma,'NOUN',dict(Gender='Fem' if w.endswith('a') else 'Masc',Number='Sing'),'A person is named by occupation, family relationship or form of address. Use the common noun citation '+lemma+' with the gender of this person.')
   for item in tokens:
    if item.get('head_start')==z['start'] and item['text'].lower() in ('sou','é') and item['dependency']=='aux:pass':
     item['dependency']='cop';reasons.add('Ser connects the speaker with their occupation, with no passive event.')
  if w in ('sujas','limpa','limpas','limpos','sujos','suja','limpo','sujo') and v=='a1' and (prev in ('está','estão','tá','são','é','quarto','quartos','cama','camas') or z['pos']=='ADJ'):
   l='limpo' if w.startswith('limp') else 'sujo'
   fix(l,'ADJ',dict(Gender='Fem' if w.rstrip('s').endswith('a') else 'Masc',Number='Plur' if w.endswith('s') else 'Sing'),'The adjective '+l+' describes the condition of the bed or room and agrees with the noun.')
  if w in ('alegria','macarrão','banho') and z['pos']!='NOUN' and (w!='banho' or prev in ('um','do','o','tomar','toma','tomei','tomo')):
   fix(w,'NOUN',dict(Gender='Fem' if w=='alegria' else 'Masc',Number='Sing'),'Here '+w+' names a feeling, food or an activity. It is a singular noun, with no finite verb ending.')
  if w in ('aqueles','aquelas','esses','essas','estes','estas') and z['dependency']=='det':
   l={'aqueles':'aquele','aquelas':'aquele','esses':'esse','essas':'esse','estes':'este','estas':'este'}[w]
   fix(l,'DET',dict(Gender='Fem' if w.endswith('as') else 'Masc',Number='Plur',PronType='Dem'),'The demonstrative '+w+' identifies a plural noun. Its citation is '+l+'.')
  if w in ('vários','várias') and z['dependency'] in ('det','amod'):
   fix('vários','DET',dict(Gender='Fem' if w.endswith('as') else 'Masc',Number='Plur',PronType='Ind'),'Vários and várias are the two genders of the same plural quantity word before the noun.')
  if w in ('casacos','pacotes','sacolas','chaves','caixas') and following=='são' and prev in ('os','as','estas','estes','esses','essas','aqueles','aquelas'):
   fix(w[:-1],'NOUN',dict(Number='Plur',Gender='Fem' if w in ('sacolas','chaves','caixas') else 'Masc'),'The plural subject of são names the things under discussion.')
  if w in ('meus','minhas','seus','suas') and prev=='são':
   l='meu' if w in ('meus','minhas') else 'seu'
   fix(l,'PRON',dict(Gender='Fem' if w.endswith('as') else 'Masc',Number='Plur',PronType='Prs',Poss='Yes'),'This possessive stands independently after são. It agrees with the things owned.')

 if v=='a1':
  if w=='elas' and 'Elas estão juntas' in s:
   fix('eles','PRON',dict(Number='Plur',Gender='Fem',Person='3',PronType='Prs'),'Elas is the subject of estão. It refers to the two family members, both female.')
  if w=='bonitas' and 'A blusa e a calça' in s:
   fix('bonito','ADJ',dict(Number='Plur',Gender='Fem'),'Bonitas describes two feminine items joined with e, so both gender and plural are marked on bonito.')
  if 'Parque da Serra' in s:
   if w=='estrelas':fix('estrela','NOUN',dict(Number='Plur',Gender='Fem'),'The common noun estrelas, plural of estrela, is capitalized as part of the name Mirante das Estrelas.')
   if w=='os' and following=='dias':
    fix('o','DET',dict(Number='Plur',Gender='Masc',Definite='Def',PronType='Art'),'The definite article os introduces dias within the time expression todos os dias.')
    z.update(dependency='det',head_start=s.index('dias'))
   if w=='todos' and following=='os':
    fix('todo','DET',dict(Number='Plur',Gender='Masc',PronType='Tot'),'Todos quantifies the recurring days in todos os dias. It modifies dias along with the article.')
    z.update(dependency='det',head_start=s.index('dias'))
  if w=='errada' and prev=='letra':
   fix('errado','ADJ',dict(Number='Sing',Gender='Fem'),'The speaker is checking whether it is the wrong letter. Errada is the adjective modifying the feminine noun letra.')
   z.update(dependency='amod',head_start=tokens[i-1]['start'])

  if w=='correta' and prev=='letra':
   fix('correto','ADJ',dict(Number='Sing',Gender='Fem'),'Correta modifies the feminine singular noun letra. The dictionary form is correto, with the adjective keeping feminine agreement in this question.')


 if v=='a2':
  if w=='dublada' and prev in ('versão','série'):
   fix('dublado','ADJ',dict(Number='Sing',Gender='Fem'),'Dublada describes the chosen language version of the show. The head noun versão or série is feminine and singular.')
   z.update(dependency='amod',head_start=tokens[i-1]['start'])
  if w in ('quantas','quantos') and following in ('batidas','graus','quilos'):
   fix('quanto','DET',dict(Number='Plur',Gender='Fem' if w=='quantas' else 'Masc',PronType='Int'),'The speaker asks for the number of units, so the interrogative quanto agrees with the following noun in the plural.')
   z.update(dependency='det',head_start=tokens[i+1]['start'])
  if w=='seca' and prev in ('está','tá') and 'torneira' in s:
   fix('seco','ADJ',dict(Number='Sing',Gender='Fem'),'Seca is the condition of the tap, contrasted with the water below the sink.')
  if w in ('dona','moça','destinatária','garçonete','técnica') and not(w=='técnica' and prev in ('escola','formação','aula','visita','parte')):
   lemma={'dona':'dono','moça':'moço','destinatária':'destinatário','garçonete':'garçom','técnica':'técnico'}[w]
   fix(lemma,'NOUN',dict(Number='Sing',Gender='Fem'),'This is a woman identified by her role or addressed directly. Preserve the feminine surface form under the noun citation '+lemma+'.')
  if w=='luz' and s[z['start']:].lower().startswith('luz à parte'):
   fix('luz','NOUN',dict(Number='Sing',Gender='Fem'),'Luz à parte is a short billing notice. The separate charge is for electricity.')
  if w=='amarela' and prev=='caixa':
   fix('amarelo','ADJ',dict(Number='Sing',Gender='Fem'),'Amarela is the color distinguishing this box from the blue one and agrees with caixa.')
   z.update(dependency='amod',head_start=tokens[i-1]['start'])
  if w in ('tomada','esteira','mala','salada') and prev in ('a','da','essa','uma','minha','sua','aquela','na','qual','esta','nessa'):
   fix(w,'NOUN',dict(Number='Sing',Gender='Fem'),'Here '+w+' names the item under discussion. Its preceding article, possessive or question word introduces a feminine singular noun.')
   if w=='salada' and prev=='a' and 'deixar a salada' in s and z['dependency']=='xcomp':
    z.update(dependency='obj');reasons.add('A salada is the item the guest declines.')
  if w=='partidas' and 'Partidas de hoje' in s:
   fix('partida','NOUN',dict(Number='Plur',Gender='Fem'),'The board heading identifies multiple departures. Partidas is the plural of partida.')
  if w in ('animada','assustada','aliviada','envergonhada','surpresa','crua') and prev in ('está','tá','estou','fiquei','ficou','estava'):
   lemma='cru' if w=='crua' else w[:-1]+'o'
   fix(lemma,'ADJ',dict(Number='Sing',Gender='Fem'),'This feminine singular adjective describes a state after '+prev+'. Its citation is '+lemma+'.')
   if prev in ('fiquei','ficou'):
    z.update(dependency='xcomp',head_start=tokens[i-1]['start']);reasons.add('The feeling is the resulting state after ficar.')
  if w=='meia' and following=='xícara' and 'Só meia xícara' in s:
   fix('meio','ADJ',dict(Number='Sing',Gender='Fem',NumType='Frac'),'A half cup is the quantity of sugar in the second recipe. Meia agrees with xícara.')
   n=tokens[i+1];n.update(pos='NOUN',tag='NOUN',lemma='xícara',morphology=dict(Gender='Fem',Number='Sing'),head_start=z['head_start'] if z['head_start']!=z['start'] else n['start'],dependency=z['dependency'])
   for t in tokens:
    if t is not n and t is not z and t['head_start']==z['start']:t['head_start']=n['start']
   z.update(dependency='amod',head_start=n['start'])
  if w=='gravam' and prev=='vocês':
   finite('gravar',3,2,'Pres','Gravam here is the present of gravar for vocês. The habitual past would be gravavam. The speaker confirms which pair records first.')
  if w=='diga' and following in ('o','seu','a'):
   finite('dizer',3,1,'Pres','The speaker asks one caller to provide a detail by using the singular imperative of dizer, diga.',mood='Imp')
  if w=='saí' and 'Saí de casa' in s:
   finite('sair',1,1,'Past','The speaker gives their actual departure time. The accented final vowel indicates first person past saí.')
  if w=='cliquei':
   finite('clicar',1,1,'Past','Cliquei reports what the speaker clicked. A regular past ending ei uses qu to keep the sound of c in clicar.')
  if w=='fico' and prev=='eu' and following=='sem':
   finite('ficar',1,1,'Pres','Here fico sem gives the result of a recurring problem, with the speaker as subject.')
 if v in ('a2','b1'):
  if w in ('alunas','professoras','meninas'):
   lemma={'alunas':'aluno','professoras':'professor','meninas':'menino'}[w]
   fix(lemma,'NOUN',dict(Gender='Fem',Number='Plur'),'The speaker is referring to a group of girls or women. Keep the feminine plural features for '+w+' under the course citation '+lemma+'.')
  if w in ('todas','todos') and following not in ('os','as') and (z['pos']=='PRON' or prev=='quer' and following=='na'):
   fix('todos','PRON',dict(Gender='Fem' if w=='todas' else 'Masc',Number='Plur',PronType='Tot'),'The entire previously named group is referred to with the independent plural pronoun todos or todas. There is no following noun to quantify.')
   if prev=='quer' and following=='na' and 'A professora quer todas na sala agora' in s:
    q=tokens[i-1];q.update(pos='VERB',tag='VERB',lemma='querer',morphology=dict(VerbForm='Fin',Person='3',Number='Sing',Tense='Pres',Mood='Ind'))
    z.update(dependency='obj',head_start=q['start'])
    reasons.add('Todas is the direct object of quer. Na sala is where the teacher wants the students.')
  if w=='tava' and prev in ('ele','ela','eu','você'):
   finite('estar',1 if prev=='eu' else 3,1,'Imp','The spoken reduction tava stands for estava. It locates the person in the past and comes from estar.', 'AUX' if z['dependency']=='cop' else 'VERB')
  if w=='essas' and prev=='levar' and following=='e' or w=='esses' and prev in ('levo','leva') and following in ('pra','ou'):
   fix('esse','PRON',dict(Number='Plur',Gender='Masc' if w=='esses' else 'Fem',PronType='Dem'),'The envelopes or boxes are understood. This independent demonstrative is the object of levar.')
   z.update(dependency='obj',head_start=tokens[i-1]['start'])
   h=tokens[i-1];h.update(lemma='levar',pos='VERB',tag='VERB')
   if prev=='levo':h.update(morphology=dict(Mood='Ind',Person='1',Number='Sing',Tense='Pres',VerbForm='Fin'))
   if prev=='leva':h.update(morphology=dict(Mood='Imp',Person='2',Number='Sing',VerbForm='Fin'))
   if following=='ou':
    tokens[i+3].update(head_start=z['start'],dependency='conj')
   reasons.add('Levo opens a question about what to take. Leva is an informal spoken instruction to take those items.' if prev!='levar' else 'Levar takes the boxes as its object.')
  if w=='outras' and prev=='as' and following=='aqui' and 'deixar as outras aqui' in s:
   fix('outro','PRON',dict(Number='Plur',Gender='Fem',PronType='Ind'),'As outras refers to the remaining boxes and is the object of deixar.')
   z.update(dependency='obj',head_start=tokens[i-2]['start'])
   tokens[i-1].update(dependency='det',head_start=z['start'])
   tokens[i+1].update(dependency='advmod',head_start=tokens[i-2]['start'])
  if w in ('ondas','rodapé') or w=='chamada' and prev=='última' or w=='salada' and 'salada de amanhã' in s:
   fix('onda' if w=='ondas' else w,'NOUN',dict(Gender='Masc' if w=='rodapé' else 'Fem',Number='Plur' if w=='ondas' else 'Sing'),{'ondas':'Waves are the plural subject. A single wave is onda.','rodapé':'Rodapé refers to the foot of the page in the form.','chamada':'Última modifies the noun chamada in the final boarding announcement.','salada':'Salada is the dish being planned for tomorrow.'}[w])
  if w in ('prateada','dourada','colorida','perdida') or w=='limpa' and 'parecer limpa' in s:
   fix(w[:-1]+'o','ADJ',dict(Gender='Fem',Number='Sing'),'Here '+w+' describes a property or identifying feature of a feminine singular item. It agrees with that item.')
  if w=='perdidos' and 'achados e perdidos' in s.lower():
   fix('perdido','ADJ',dict(Gender='Masc',Number='Plur'),'Perdidos stands for objetos perdidos in the conventional department name achados e perdidos. It is a nominalized adjective.')
   z.update(dependency='conj',head_start=tokens[i-2]['start'])
   reasons.add('Achados and perdidos are joined by e within the name of one service.')
  if w=='quantas' and following in ('pessoas','cadeiras','alunas','horas'):
   fix('quanto','DET',dict(Number='Plur',Gender='Fem',PronType='Int'),'A question about a count. Quantas agrees with the feminine plural noun that follows.')
  if w=='entendo' and prev=='eu':
   finite('entender',1,1,'Pres','Entendo reports what the speaker understands. The stem here is entend from entender.')
  if w=='vimos' and prev=='nós' and ('mar' in s or 'ilha' in s or 'ontem' in s):
   finite('ver',1,2,'Past','The group is reporting what they saw on a particular visit. Vimos here is the completed past of ver, with a visual object.')
  if w=='para' and 'ônibus para nos dois terminais' in s:
   finite('parar',3,1,'Pres','The bus stops at both terminals. Para in this timetable is the present form of parar.')

  if w=='sugiro' and prev=='eu':
   finite('sugerir',1,1,'Pres','The speaker offers a suggestion with eu sugiro. The stem vowel changes from e to i.')
  if w=='sugere' and prev in ('você','ela'):
   finite('sugerir',3,1,'Pres','Sugere is the present of sugerir with você or ela when someone offers or is asked for a suggestion.')
  if w=='acrescente' and prev in ('','.','?',','):
   finite('acrescentar',3,1,'Pres','The recipe tells one person to add an ingredient. Acrescente is an instruction addressed to você.',mood='Imp')
  if w in ('devem','devemos') and following in ('sair','esperar','levar','trazer','chegar'):
   finite('dever',1 if w=='devemos' else 3,2,'Pres','The speaker is asking about plans or giving instructions to the group. The present of dever agrees with the people doing the next action.')

  if w in ('ambos','ambas') and following in ('os','as'):
   fix('ambos','DET',dict(Gender='Fem' if w=='ambas' else 'Masc',Number='Plur',PronType='Tot'),'The two items are taken together. Before the definite plural article use ambos or its feminine form ambas.')
  if w=='primeira' and following=='via':
   fix('primeiro','ADJ',dict(Number='Sing',Gender='Fem',NumType='Ord'),'Primeira marks the order of the two copies. It modifies via.')
  if w=='van' and prev in ('a','da','na','pra','uma'):
   fix('van','NOUN',dict(Number='Sing',Gender='Fem'),'The speaker needs change to pay for a ride in a van. Van names the vehicle.')
  if w=='tamanho' and prev in ('que','o','de','desse','outro','meu'):
   fix('tamanho','NOUN',dict(Number='Sing',Gender='Masc'),'Tamanho names the size of a product or item of clothing.')
  if w=='folhas' and ('grampeador' in s or 'papel' in s):
   fix('folha','NOUN',dict(Number='Plur',Gender='Fem'),'Here folhas refers to multiple sheets of paper, plural of folha.')
  if w=='quantas' and following in ('etapas','páginas','pessoas','opções','cópias','fileiras'):
   fix('quanto','DET',dict(Number='Plur',Gender='Fem',PronType='Int'),'Quantas asks for the number of items named by the next feminine plural noun.')
  if w=='azuis' and prev=='são' and ('envelopes' in s.lower() or 'os meus são azuis' in s.lower()):
   fix('azul','ADJ',dict(Number='Plur',Gender='Masc'),'Azuis describes the color of the envelopes. The plural of azul changes l to is.')
  if w in ('meus','minhas','seus','suas') and prev in ('os','as') and following in ('.','?','!','estão','estavam','chegaram','são',','):
   fix('meu' if w.startswith('m') else 'seu','PRON',dict(Number='Plur',Gender='Masc' if w.endswith('s') and not w.endswith('as') else 'Fem',Poss='Yes',PronType='Prs'),'The possessive stands in place of an identifiable plural noun from this exchange. The preceding article agrees in gender and number.')
  if w in ('diretoras','médicas','vendedoras','amigas','enfermeiras'):
   lemma={'diretoras':'diretor','médicas':'médico','vendedoras':'vendedor','amigas':'amigo','enfermeiras':'enfermeiro'}[w]
   fix(lemma,'NOUN',dict(Number='Plur',Gender='Fem'),'This group of women is referred to with a feminine plural form of the person noun '+lemma+'.')
  if w=='disque' and (prev in ('','.',',','!','?') or z['dependency']=='ROOT'):
   finite('discar',3,1,'Pres','The recorded menu gives a direct instruction to one caller. Discar uses qu before e in the imperative disque.',mood='Imp')
  if (w,following) in [('se','lembra'),('me','lembro')]:
   z.update(dependency='expl',head_start=tokens[i+1]['start'])
   reasons.add('The clitic belongs to lembrar-se and agrees with the subject of the act of remembering.')
  if (prev,w) in [('se','lembra'),('me','lembro')]:
   finite('lembrar',1 if w=='lembro' else 3,1,'Pres','Lembro is a present verb in me lembro de, and lembra is the corresponding third person form in se lembra de.')
  if w in ('primeiro','primeira','último','última') and following in ('via','fileira'):
   fix('primeiro' if w.startswith('p') else 'último','ADJ',dict(Gender='Fem' if w.endswith('a') else 'Masc',Number='Sing',NumType='Ord'),'The adjective places the copy or row in a sequence and agrees with the feminine noun.')
  if w in ('datas','opções') and i>=2 and tokens[i-2]['text'].lower()=='ambas' and following=='estão' and i+2<len(tokens):
   if tokens[i+2]['text'] in ('certas','disponíveis'):
    pred=tokens[i+2];z.update(dependency='nsubj',head_start=pred['start'])
    tokens[i+1].update(dependency='cop',head_start=pred['start'])
    if pred['head_start'] in (z['start'],tokens[i+1]['start']):pred.update(dependency='ROOT',head_start=pred['start'])
    reasons.add('The two dates or options are the subject of the plural adjective following estão.')

  if w=='diretora' and prev in ('a','da','uma','essa','nossa','minha','e'):
   fix('diretor','NOUN',dict(Gender='Fem',Number='Sing'),'The school principal is a woman. Diretora is the singular feminine member of the diretor pair.')
  if w in ('minúscula','minúsculas','maiúscula','maiúsculas') and ('letra' in s or 'caractere' in s):
   fix(w.removesuffix('s')[:-1]+'o','ADJ',dict(Gender='Fem',Number='Plur' if w.endswith('s') else 'Sing'),'The adjective indicates the case of one or several letters and agrees with the feminine noun letra, including when understood.')
   if prev=='letras':
    z.update(head_start=tokens[i-1]['start'],dependency='amod')
    reasons.add('The adjective after letras describes those letters directly.')
  if w in ('caractere','caracteres'):
   fix('caractere','NOUN',dict(Gender='Masc',Number='Plur' if w.endswith('s') else 'Sing'),'The count for a sign-up field is in characters. The singular is caractere and the plural is caracteres.')
  if w=='letras' and following in ('minúsculas','maiúsculas'):
   fix('letra','NOUN',dict(Gender='Fem',Number='Plur'),'The user enters several letters. Letras is the plural object modified by the letter case.')
   if prev=='use':
    z.update(head_start=tokens[i-1]['start'],dependency='obj')
    reasons.add('Letras is the object of the instruction use.')
  if w in ('primeira','segunda') and following=='tentativa':
   fix(w[:-1]+'o','ADJ',dict(Gender='Fem',Number='Sing',NumType='Ord'),'An ordinal adjective distinguishes one form submission from another.')
  if w=='inválida' and prev=='é':
   fix('inválido','ADJ',dict(Gender='Fem',Number='Sing'),'Inválida describes the rejected date. It agrees with data.')
  if w=='pasta' and prev in ('que','a','essa','uma','na','da'):
   fix('pasta','NOUN',dict(Gender='Fem',Number='Sing'),'Pasta names the folder that holds the work.')
  if w=='ocupada' and 'linha' in s.lower():
   fix('ocupado','ADJ',dict(Gender='Fem',Number='Sing'),'Ocupada describes a busy telephone line. It agrees with linha.')
  if w in ('concluída','concluído') and ('está' in s or 'Situação' in s):
   fix('concluído','ADJ',dict(Gender='Fem' if w.endswith('a') else 'Masc',Number='Sing'),'This is a status description of a completed service, request or activity.')
  if w=='pedido' and following in ('31','32'):
   fix('pedido','NOUN',dict(Number='Sing',Gender='Masc'),'Each numbered help request is identified by the noun pedido.')
  if w=='teste' and 'Teste a nova senha' in s:
   finite('testar',3,1,'Pres','The instruction asks the reader to try the new password. Teste is the imperative for você.',mood='Imp')
  if w=='câmera' and prev in ('a','minha','da','essa'):
   fix('câmera','NOUN',dict(Gender='Fem',Number='Sing'),'The camera is the device being switched off or checked during a video call.')

  if w=='aposentada' and prev=='é':
   fix('aposentado','ADJ',dict(Gender='Fem',Number='Sing'),'Aposentada describes the present retirement status of the speaker’s mother.')
  if w in ('vendedora','candidata','cozinheira'):
   fix(w[:-1] if w=='vendedora' else w[:-1]+'o','NOUN',dict(Gender='Fem',Number='Sing'),'The role or profession refers to one woman. This is the feminine form of the job or applicant noun.')
  if w=='horários' and following=='da':
   fix('horário','NOUN',dict(Number='Plur',Gender='Masc'),'The heading introduces multiple work schedules for the following week.')
  if w=='folga' and following=='no':
   fix('folga','NOUN',dict(Gender='Fem',Number='Sing'),'The short schedule entry names a day off, with no verb.')
  if w=='van' and prev=='de':
   fix('van','NOUN',dict(Gender='Fem',Number='Sing'),'De van identifies the means of transport to work.')
  if w=='extras' and prev=='horas':
   fix('extra','ADJ',dict(Gender='Fem',Number='Plur'),'Extras agrees with the plural horas in the expression for overtime. The base adjective is extra.')
  if w=='quantas' and following=='foram':
   fix('quanto','PRON',dict(Gender='Fem',Number='Plur',PronType='Int'),'The question asks for the number of hours. Quantas stands for quantas horas.')
  if w=='certas' and prev=='estão':
   fix('certo','ADJ',dict(Gender='Fem',Number='Plur'),'Certas describes two correct entries. The feminine plural agrees with the pair.')
  if w=='quantos' and following=='foram':
   fix('quanto','PRON',dict(Gender='Masc',Number='Plur',PronType='Int'),'The speaker asks for a total. Quantos takes the place of the named masculine plural group.')
  if w in ('certas','erradas') and prev=='estão':
   fix('certo' if w=='certas' else 'errado','ADJ',dict(Gender='Fem',Number='Plur'),'The description applies to the feminine subjects together and takes feminine plural agreement.')
  if w in ('ouço','ouve','ouvem') and not prev=='que':
   finite('ouvir',1 if w=='ouço' else 3,2 if w=='ouvem' else 1,'Pres','The speaker describes hearing a voice or noise. Ouço is the present first person. Ouve and ouvem preserve v.')
  if w in ('doía','doíam'):
   finite('doer',3,2 if w=='doíam' else 1,'Imp','The speaker describes an ongoing ache in the past. Doía and doíam agree with the body part or parts that hurt.')
  if w=='seca' and 'pele' in s:
   fix('seco','ADJ',dict(Gender='Fem',Number='Sing'),'Seca describes the condition of the skin, agreeing with the feminine singular pele.')
  if w in ('quebrei','tomei'):
   finite('quebrar' if w=='quebrei' else 'tomar',1,1,'Past','The speaker reports their own completed action or experience using the regular first person preterite in -ei.')
  if w=='tomou' and 'vacina' in s:
   finite('tomar',3,1,'Past','Tomou expresses a completed vaccination of a single subject, with third-person agreement.')
  if w=='laudo' and prev in ('o','um'):
   fix('laudo','NOUN',dict(Gender='Masc',Number='Sing'),'The definite or indefinite article introduces the medical report, laudo.')
  if w in ('parecida','parecidas','parecido','parecidos') and following=='com':
   fix('parecido','ADJ',dict(Gender='Fem' if 'a' in w[-2:] else 'Masc',Number='Plur' if w.endswith('s') else 'Sing'),'Parecido com describes similarity. The adjective agrees with the subject being compared.')
  if w=='quantas' and following=='sessões':
   fix('quanto','DET',dict(Gender='Fem',Number='Plur',PronType='Int'),'Quantas asks for the number of sessions. It modifies sessões in the feminine plural.')
   z.update(dependency='det',head_start=tokens[i+1]['start'])
  if w in ('laudo','mutirão','vidro','certificado','certificados','fim') and (w not in ('fim','vidro') or following in ('da','de','.',',','é','a','?','!','com','e','do','das','dos','está','não') or prev in ('o','de','um')):
   fix(w.rstrip('s'),'NOUN',dict(Gender='Masc',Number='Plur' if w.endswith('s') else 'Sing'),'The noun here denotes a report, group effort, material, certificate or end point. The article or prepositional phrase and the rest of the clause establish that reading.')
  if w in ('parecida','parecidas','parecido','parecidos') and (prev in ('é','são','muito','bem','era','eram') or following=='com'):
   fix('parecido','ADJ',dict(Gender='Fem' if w.rstrip('s').endswith('a') else 'Masc',Number='Plur' if w.endswith('s') else 'Sing'),'The speaker compares the appearance of two places. Parecido agrees with the subject in a description of similarity.')
  if w in ('noiva','cunhada','sobrinha','escritora'):
   fix(w[:-1]+('' if w=='escritora' else 'o'),'NOUN',dict(Gender='Fem',Number='Sing'),'The feminine person noun denotes the bride, sister-in-law, niece or writer. It shares a dictionary entry with the masculine form and keeps feminine agreement.')
  if w in ('divorciada','divorciado','divertida','divertido') and prev in ('sou','é','está','era','foi','ficou','muito','jogo'):
   fix(w[:-1]+'o','ADJ',dict(Gender='Fem' if w.endswith('a') else 'Masc',Number='Sing'),'The adjective describes a marital status or the impression an event made. It agrees with the person or event described.')
  if w=='solteira' and prev=='de' and 'sobrenome' in s:
   fix('solteiro','ADJ',dict(Gender='Fem',Number='Sing'),'Solteira refers to the woman in sobrenome de solteira. The citation uses solteiro.')
  if w in ('dezenas','mudas') and (w=='dezenas' and following=='de' or w=='mudas' and ('horta' in s or 'tomate' in s)):
   fix(w[:-1],'NOUN',dict(Gender='Fem',Number='Plur'),'Dezenas names groups of ten and mudas denotes young plants in the school garden. Each is a feminine plural common noun here.')
  if w=='votaram':
   finite('votar',3,2,'Past','The plural subject cast a vote on a completed occasion. The ending -aram marks the third-person plural preterite.')
  if w in ('feito','feita','feitos','feitas') and following=='de':
   fix('feito','ADJ',dict(Gender='Fem' if w.rstrip('s').endswith('a') else 'Masc',Number='Plur' if w.endswith('s') else 'Sing'),'Feito de specifies what material an object is made of. The adjectival participle agrees in gender and number with the object.')
 if v=='a2' and w=='dor' and 'Sinto dor na barriga' in s:
  z.update(dependency="obj",head_start=0)
  fix('dor','NOUN',dict(Gender='Fem',Number='Sing'),'Dor names the pain felt in the abdomen. It is the singular feminine object of sinto.')
 if v=='a2' and w=='horários' and 'Horários de sexta' in s:
  fix('horário','NOUN',dict(Gender='Masc',Number='Plur'),'The heading announces several times in the Friday schedule. Horários is the regular masculine plural of horário.')
 if v=='a2' and w=='são' and s=='As duas entradas são parecidas.':
  z.update(dependency='cop')
  reasons.add('São links the plural subject entradas to the adjective parecidas. The two entrances resemble each other, so there is no passive action.')
 if v=='a2' and w=='diretora' and s=='É melhor separar o original pra diretora.':
  fix('diretor','NOUN',dict(Gender='Fem',Number='Sing'),'Diretora refers to the woman in charge of the school. The noun has the feminine form of the occupational headword diretor.')
 if v=='b1':
  if w in ('moça','enteada','dona','sogra','afilhada','diretora') and not (w=='dona' and following in ('vera','rosa','maria','lúcia','ana')):
   fix(w[:-1]+('' if w=='diretora' else 'o'),'NOUN',dict(Gender='Fem',Number='Sing'),'This person noun is the feminine counterpart of the citation. Its determiner and reference identify a woman.')
  if w in ('dias','voos','irmãs','passagens') and not (w=='dias' and prev=='senhor'):
   fix(dict(dias='dia',voos='voo',irmãs='irmã',passagens='passagem')[w],'NOUN',dict(Gender='Fem' if w in ('irmãs','passagens') else 'Masc',Number='Plur'),'This plural refers to calendar days, flights, sisters or tickets. Its determiner or quantity agrees with a plural noun.')
  if w=='os' and prev=='todos' and following=='dias':
   fix('o','DET',dict(Number='Plur',Gender='Masc',Definite='Def',PronType='Art'),'In todos os dias, os is the definite article that agrees with dias.')
   z.update(dependency='det',head_start=tokens[i+1]['start'])
  if w in ('agitada','confusa','grata','brava','adiantada','listrada','estampada','errada','inteira') or (w=='surpresa' and prev in ('fiquei','muito','estava')) or (w=='prevista' and prev in ('hora','data','estava','está')) or (w=='sozinha' and prev in ('curso','trabalho','projeto','tudo','viajar','resolver')):
   n=w[:-1]+'o'
   fix(n,'ADJ',dict(Gender='Fem',Number='Sing'),'Here '+w+' describes the feminine person or object. The adjective agrees with that referent and the citation uses the masculine singular.')
   if prev in ('equipe','praça','tampa','escola','caixa','hora','versão','coisa','bolsa','mala') and tokens[i-1]['pos']=='NOUN' and tokens[i-1]['head_start']!=z['start']:
    if z['dependency']!='amod' or z['head_start']!=tokens[i-1]['start']:
     z.update(dependency='amod',head_start=tokens[i-1]['start'])
     reasons.add('The following adjective qualifies the preceding noun directly within the same noun phrase.')
  if w in ('frágeis','listradas','estampadas','adiantados','confirmados') and (w!='confirmados' or prev=='nomes'):
   fix(dict(frágeis='frágil',listradas='listrado',estampadas='estampado',adiantados='adiantado',confirmados='confirmado')[w],'ADJ',dict(Gender='Masc' if w.endswith('os') or prev in ('objetos','produtos') else 'Fem',Number='Plur'),'The plural describes the group or items, including fragile goods and the status of the names on the list.')
   if prev in ('nomes','objetos','peças') and tokens[i-1]['head_start']!=z['start']:z.update(dependency='amod',head_start=tokens[i-1]['start'])
  if w=='inveja' and prev in ('senti','com','de','foi','a'):
   fix('inveja','NOUN',dict(Gender='Fem',Number='Sing'),'Inveja names the feeling experienced by the speaker.')
   if prev=='senti':z.update(dependency='obj',head_start=tokens[i-1]['start'])
  if w=='chamada' and prev=='a' and ('Salvador' in s or 'embarque' in s):
   fix('chamada','NOUN',dict(Gender='Fem',Number='Sing'),'The passenger heard the boarding announcement. Chamada is the noun for that announcement.')
  if w=='visto' and prev in ('sem','o','um','do','de') and any(x in s.lower() for x in ('imigração','viajou','passaporte','viagem','visto pra')):
   fix('visto','NOUN',dict(Gender='Masc',Number='Sing'),'Visto is the visa required for travel. The preposition or article introduces a travel document.')
  if w=='mala' and prev in ('minha','sua','a','pela','uma') and ('bagagem' in s or 'etiqueta' in s or 'mala não chegou' in s):
   fix('mala','NOUN',dict(Gender='Fem',Number='Sing'),'The speaker is reporting a missing suitcase or identifying it from its tag.')
  if w=='menores' and following=='de' and 'menores de idade' in s:
   fix('menor','NOUN',dict(Gender='Masc',Number='Plur'),'Menores here denotes participants under legal age and is the plural of the person noun menor.')
  if w in ('arrepender','comprometer') and prev in ('me','se','nos'):
   fix(w,'VERB',dict(VerbForm='Inf'),'The modal or expression of desire governs the infinitive, with a separate preceding reflexive pronoun.')
   if tokens[i-1]['dependency'] not in ('expl','expl:pv','obj') or tokens[i-1]['head_start']!=z['start']:
    tokens[i-1].update(pos='PRON',tag='PRON',dependency='expl',head_start=z['start'])
    reasons.add('The pronoun is the pronominal element of the immediately following infinitive.')
  if w in ('juntos','juntas'):
   if prev in ('almoçavam','fazemos','fizemos','estudávamos','trabalhávamos','compramos') or (w=='juntas' and prev=='inscrição'):
    t=next((it for it in reversed(tokens[:i]) if it['pos']=='VERB' and it['morphology'].get('Number')=='Plur'),None)
    if t:
     fix('junto','ADJ',dict(Gender='Fem' if w=='juntas' else 'Masc',Number='Plur'),'Juntos or juntas agrees with the people who acted together.')
     if z['head_start']!=t['start'] or z['dependency']!='xcomp':
      z.update(dependency='xcomp',head_start=t['start'])
      reasons.add('The agreeing adjective describes the people doing the action together, independent of the intervening object or following time phrase.')
  if w=='mais' and following in ('seguros','velhos','jovens') and z['pos']!='ADV':
   fix('mais','ADV',{},'Mais before this plural adjective expresses degree.')
   z.update(dependency='advmod',head_start=tokens[i+1]['start'])
  if w=='minhas' and prev=='as' and following=='prontas':
   n=tokens[i+1];h=n['head_start']
   if n['dependency']=='obj' and h!=z['start']:
    z.update(dependency='obj',head_start=h)
    n.update(dependency='xcomp',head_start=h)
    tokens[i-1].update(dependency='det',head_start=z['start'])
    reasons.add('As minhas stands for my copies. It is the object of levar. Prontas describes their state at delivery.')

  if w=='comunicado' and following=='aos' and s.startswith('Comunicado aos moradores'):
   fix('comunicado','NOUN',dict(Gender='Masc',Number='Sing'),'A notice to residents is the heading of this letter. Comunicado names the notice.')
  if w=='listradas' and prev=='são':
   for u in tokens[:i]:
    if u['head_start']==z['start'] and u['dependency'] in ('aux:pass','nsubj:pass'):
     u.update(dependency='cop' if u['dependency']=='aux:pass' else 'nsubj')
     reasons.add('Listradas describes a pattern on the shirts. São links that property to camisas.')
  if w=='elas' and prev in ('com','por','para','entre','sem','sobre') and z['pos']=='PRON':
   fix('eles','PRON',dict(Gender='Fem',Number='Plur',Person='3',PronType='Prs'),'After the preposition, elas resumes a previously named group in the feminine plural.')
  if w in ('organizar','apressar','concentrar','esgotar') and prev in ('me','se','nos') and i>=2 and tokens[i-2]['text'].lower() in ('preciso','precisa','consigo','consegue','vou','vão','tentar'):
   v2=tokens[i-2];modal=v2['text'].lower()
   fix(w,'VERB',dict(VerbForm='Inf'),'A modal or future auxiliary governs the infinitive '+w+' here. The pronoun immediately before it refers to the same subject.')
   r=tokens[i-1]
   if r['dependency'] not in ('obj','expl','expl:pv') or r['head_start']!=z['start'] or r['pos']!='PRON':
    r.update(lemma='se' if prev=='se' else 'eu',pos='PRON',tag='PRON',head_start=z['start'],dependency='expl',morphology=dict(Person='3' if prev=='se' else '1',PronType='Prs',Reflex='Yes'))
    reasons.add('The pronoun belongs to the following infinitive. Se introduces no subordinate clause in this sentence.')
   if modal in ('vou','vão'):
    if v2['lemma']!='ir' or v2['pos']!='AUX' or v2['dependency']!='aux' or v2['head_start']!=z['start']:
     v2.update(lemma='ir',pos='AUX',tag='AUX',morphology=dict(Person='1' if modal=='vou' else '3',Number='Sing' if modal=='vou' else 'Plur',Tense='Pres',Mood='Ind',VerbForm='Fin'),head_start=z['start'],dependency='aux')
     reasons.add('Vou and vão are forms of the auxiliary ir introducing a future plan or prediction here.')
   elif modal!='tentar':
    if modal in ('preciso','precisa') and (v2['pos']!='VERB' or v2['lemma']!='precisar'):
     v2.update(lemma='precisar',pos='VERB',tag='VERB',morphology=dict(Person='1' if modal=='preciso' else '3',Number='Sing',Tense='Pres',Mood='Ind',VerbForm='Fin'))
     reasons.add('Preciso or precisa expresses a need for the speaker or addressee to do something.')
    if v2['head_start']==z['start'] and z['dependency'].lower()=='root':
     v2.update(dependency=z['dependency'],head_start=v2['start'])
     for t in tokens:
      if t['head_start']==z['start'] and t['dependency']=='punct':t['head_start']=v2['start']
    if z['dependency']!='xcomp' or z['head_start']!=v2['start']:
     z.update(dependency='xcomp',head_start=v2['start'])
     reasons.add('The person needing or managing to do something is also the subject of this infinitive complement.')
  if w in ('vou','vão') and following in ('tentar','me','se') and any(s1 in s.lower() for s1 in ('vou tentar me concentrar','vou me apressar','vão se esgotar')) and z['dependency']=='aux':
   finite('ir',1 if w=='vou' else 3,1 if w=='vou' else 2,'Pres','The speaker announces a plan or makes a prediction with the auxiliary ir.','AUX')
  if w in ('limpa','tranquilas','prontas','esgotada','esgotados','ocupada') and (prev in ('estiver','mais','ficam','internet','sessão','tá','está') or w=='ocupada' and 'sala' in s.lower()):
   adj=dict(limpa='limpo',tranquilas='tranquilo',prontas='pronto',esgotada='esgotado',esgotados='esgotado',ocupada='ocupado')[w]
   fix(adj,'ADJ',dict(Gender='Masc' if w.endswith('os') else 'Fem',Number='Plur' if w.endswith('s') else 'Sing'),'The state described by '+w+' agrees with the person, room, item or show being described.')
   if prev in ('tá','está') and tokens[i-1]['dependency']=='aux:pass':
    tokens[i-1].update(dependency='cop')
    for t in tokens:
     if t['head_start']==z['start'] and t['dependency']=='nsubj:pass':t['dependency']='nsubj'
    reasons.add('The room is currently in use. Tá links this state to the subject.')
   if w=='esgotados' and prev=='internet':
    z.update(dependency='amod',head_start=tokens[i-3]['start'])
    reasons.add('The notice reports the status of the online tickets. Esgotados agrees with ingressos.')
   if w=='esgotada' and prev=='sessão':z.update(dependency='amod',head_start=tokens[i-1]['start'])
  if w=='ingressos' and following=='pela':
   fix('ingresso','NOUN',dict(Gender='Masc',Number='Plur'),'The ticket office notice describes which tickets are still available.')
  if w=='primeira' and following in ('versão','gravação'):
   fix('primeiro','ADJ',dict(Gender='Fem',Number='Sing',NumType='Ord'),'This ordinal identifies the earlier of two versions or recordings.')
  if w=='camarim' and prev=='pro':
   fix('camarim','NOUN',dict(Gender='Masc',Number='Sing'),'Pro camarim names the destination of the costume.')
   t=next(x for x in tokens[:i] if x['text'].lower()=='leve')
   z.update(dependency='obl',head_start=t['start'])
   tokens[i-1].update(lemma='para o',pos='ADP',tag='ADP',dependency='case',head_start=z['start'],morphology=dict(Gender='Masc',Number='Sing'))
  if w=='direita' and prev=='digo':
   fix('direita','NOUN',dict(Gender='Fem',Number='Sing'),'The speaker is naming the right side of the stage from the viewpoint of a performer.')
  if w=='toda' and following=='hora':
   fix('todo','DET',dict(Gender='Fem',Number='Sing',PronType='Tot'),'Toda hora means repeatedly. Toda agrees with the time unit hora.')
  if w=='juntos' and prev=='resumo':
   t=next((t for t in reversed(tokens[:i]) if t['text'].lower()=='terminar'),None)
   if t and z['head_start']!=t['start']:
    z.update(dependency='xcomp',head_start=t['start'])
    reasons.add('Juntos describes the two classmates finishing the summary together. Resumo is singular.')
  if w=='juntas' and prev=='mãos':
   fix('junto','ADJ',dict(Gender='Fem',Number='Plur'),'Juntas qualifies the hands in the photo. Mãos is feminine plural.')
   z.update(dependency='amod',head_start=tokens[i-1]['start'])
  if w=='maiores' and prev=='letras':
   fix('maior','ADJ',dict(Gender='Fem',Number='Plur',Degree='Cmp'),'Maiores is the plural of the comparative maior. It specifies a larger type size.')
  if w=='tanta' and following=='pressa':
   fix('tanto','DET',dict(Gender='Fem',Number='Sing'),'Tanta gives the degree of haste. Its form agrees with the noun pressa.')
   if z['head_start']==z['start']:
    t=tokens[i+1];t.update(dependency=z['dependency'],head_start=t['start'])
    for p in tokens:
     if p['head_start']==z['start'] and p['dependency'] in ('punct','obl'):p.update(head_start=t['start'])
    z.update(dependency='det',head_start=t['start'])
  if w=='quantas' and following in ('modalidades','pessoas'):
   fix('quanto','DET',dict(Gender='Fem',Number='Plur',PronType='Int'),'Quantas asks for the number of people or events and agrees with the following feminine plural noun.')
  if w=='jogos' and following=='do':
   fix('jogo','NOUN',dict(Gender='Masc',Number='Plur'),'The games on the schedule form a set. Jogos is the plural of jogo.')
  # Reviewed event, ingredient and housing descriptions.
  if w in ('funcionária','síndica','proprietária','inquilina','cuidadora','vegetariana','vegetarianas') and (w not in ('vegetariana','vegetarianas') or prev in ('quatro','a')):
   base={'funcionária':'funcionário','síndica':'síndico','proprietária':'proprietário','inquilina':'inquilino','cuidadora':'cuidador','vegetariana':'vegetariano','vegetarianas':'vegetariano'}[w]
   fix(base,'NOUN',dict(Gender='Fem',Number='Plur' if w.endswith('s') else 'Sing'),'The person in this exchange is identified by role or diet. '+z['text']+' is the feminine form of the paired personal noun '+base+'.')
  if w=='mínima' and prev=='idade':
   fix('mínimo','ADJ',dict(Gender='Fem',Number='Sing'),'Mínima sets the lower limit for idade. It is the feminine singular of mínimo.')
  if w=='nova' and prev=='a' and following=='por' and 'mandar a nova' in s:
   fix('novo','ADJ',dict(Gender='Fem',Number='Sing'),'A nova refers back to the new declaration that will replace the earlier document.')
  if w=='ensino' and 'Ensino a distância' in s and following=='a':
   fix('ensino','NOUN',dict(Gender='Masc',Number='Sing'),'The heading names the method of instruction, ensino a distância. Ensino is the noun.')
  if w=='a' and prev=='ensino' and following=='distância':
   fix('a','ADP',{},'In ensino a distância, a marks the manner of instruction. It is a preposition.')
   z.update(head_start=tokens[i+1]['start'],dependency='case')
   tokens[i+1].update(head_start=tokens[i-1]['start'],dependency='nmod')
  if w in ('certos','esgotados','incluída','confirmada','congelados','apimentada','azeda','diurna','sozinha','pesadas','assada','secas','razoáveis','branca'):
   base={'certos':'certo','esgotados':'esgotado','incluída':'incluído','confirmada':'confirmado','congelados':'congelado','apimentada':'apimentado','azeda':'azedo','diurna':'diurno','sozinha':'sozinho','pesadas':'pesado','assada':'assado','secas':'seco','razoáveis':'razoável','branca':'branco'}[w]
   applies={'certos':prev=='nomes','esgotados':prev=='ingressos','incluída':prev in ('digital','taxa'),'confirmada':prev in ('turma','já'),'congelados':prev=='legumes','apimentada':prev in ('está','carne'),'azeda':prev in ('está','ficou'),'diurna':prev=='turma','sozinha':prev in ('cozinhar','reais','adiantados','sair','oficina'),'pesadas':prev in ('mais','são') and 'cadeira' in s.lower() or 'guardar as mais pesadas' in s.lower(),'assada':prev in ('batata','banana'),'secas':prev=='estavam' or following=='quando','razoáveis':prev=='são' and 'condições' in s,'branca':prev=='na' and following=='usei'}[w]
   if applies:
    fix(base,'ADJ',dict(Gender='Masc' if w in ('certos','esgotados','congelados') else 'Fem',Number='Plur' if w.endswith('s') else 'Sing'),{'pesadas':'Pesadas describes the weight of the chairs. It agrees with cadeiras even when the noun is left out.','razoáveis':'Razoáveis describes condições. This adjective has one form for both genders and agrees with the feminine plural subject here.','secas':'The towels were already dry. Secas gives their state, in agreement with toalhas.','sozinha':'Sozinha means without help or company and agrees with the person or school referred to.','branca':'Na branca refers to the white bowl mentioned earlier. Branca retains its feminine adjective form.'}.get(w,z['text']+' describes the property or current state of the item named here. It is the agreeing form of the adjective '+base+'.'))
    if w in ('esgotados','confirmada','incluída','congelados') and z['dependency']=='acl':z['dependency']='amod'
    if w=='pesadas' and prev=='são':
     for it in tokens:
      if it['head_start']==z['start'] and it['dependency'] in ('nsubj:pass','aux:pass'):
       it.update(dependency='cop' if it['dependency']=='aux:pass' else 'nsubj')
       if it['text'].lower()=='algumas':
        it.update(lemma='algum',pos='PRON',tag='PRON',morphology={'Number':'Plur','Gender':'Fem','PronType':'Ind'})
    if w=='pesadas' and prev=='mais' and i>=3 and tokens[i-3]['text'].lower()=='guardar':
     z.update(head_start=tokens[i-3]['start'],dependency='obj')
     tokens[i-1].update(head_start=z['start'],dependency='advmod')
     tokens[i-2].update(head_start=z['start'],dependency='det')
  if w=='frita' and prev=='batata':
   fix('frito','ADJ',dict(Gender='Fem',Number='Sing'),'Frita is the feminine participial description of the cooking method for batata on this menu.')
   z.update(dependency='amod',head_start=tokens[i-1]['start'])
  if w=='ocupadas' and prev in ('estão','mãos'):
   fix('ocupado','ADJ',dict(Gender='Fem',Number='Plur'),'Ocupadas describes hands that are full or places already taken. The adjective agrees with the feminine plural noun.')
  if w=='trocas' and following=='de' and 'Trocas de turma' in s:
   fix('troca','NOUN',dict(Number='Plur',Gender='Fem'),'Trocas refers to moves between study groups. It is the plural subject of valem.')
  if w=='salada' and prev in ('a','—','') and following in ('à','de'):
   fix('salada','NOUN',dict(Gender='Fem',Number='Sing'),'Salada is the name of a dish in the recipe or order.')
  if w=='pitada' and prev in ('uma','só'):
   fix('pitada','NOUN',dict(Gender='Fem',Number='Sing'),'Uma pitada measures a small amount of an ingredient.')
  if w=='comida' and prev=='guardo':
   fix('comida','NOUN',dict(Gender='Fem',Number='Sing'),'Comida is the food a person offers to keep for late arrivals, the object of guardo.')
  if w=='guardo' and following=='comida':
   fix('guardar','VERB',dict(VerbForm='Fin',Mood='Ind',Person='1',Tense='Pres',Number='Sing'),'Guardo is the first-person present of guardar in an offer to keep food for others.')
  if w=='azuis' and prev=='dos' and 'qual dos azuis' in s:
   fix('azul','ADJ',dict(Gender='Masc',Number='Plur'),'Dos azuis picks out the blue containers in contrast to the one with white tape. The omitted noun is potes.')
  if w=='todas' and (prev=='ler' or prev==',' and following=='na' and 'horas' in s):
   fix('todos','PRON',dict(Gender='Fem',Number='Plur',PronType='Tot'),'Todas resumes the whole group of labels or class hours already mentioned, without a following noun.')
  if w=='toda' and following=='vez':
   fix('todo','DET',dict(Number='Sing',Gender='Fem',PronType='Tot'),'Toda vez que refers to each occasion. Toda is the feminine singular determiner for vez.')
  if w=='respeitem' and prev=='todos':
   fix('respeitar','VERB',dict(VerbForm='Fin',Mood='Sub',Tense='Pres',Person='3',Number='Plur'),'Peço que todos respeitem expresses a request to the whole group. Respeitem is the present subjunctive of respeitar with todos.')
  if w=='elas' and prev=='pra':
   fix('eles','PRON',dict(Gender='Fem',Number='Plur',Person='3',PronType='Prs'),'The recipient after spoken pra is the previously mentioned group of women.')
   tokens[i-1].update(head_start=z['start'],dependency='case',pos='ADP',tag='ADP',lemma='para')
  if w in ('quantas','quantos') and prev in ('lembra','sabe') and following in ('responderam','faltaram','entregaram','vieram','tem'):
   fix('quanto','PRON',dict(Gender='Fem' if w=='quantas' else 'Masc',Number='Plur',PronType='Int'),'The indirect question asks how many members of the previously named group. The interrogative pronoun carries the gender of that group.')
   if following!='tem' and z['dependency']!='nsubj':
    z.update(dependency='nsubj',head_start=tokens[i+1]['start'])
    reasons.add('The people counted are the ones who came, answered, missed the event or submitted the work.')
  if w in ('vinte','quarenta') and prev=='outros' and following in ('ele','amanhã'):
   fix(w,'NUM',dict(NumType='Card'),'The stated amount of money is the object of the transfer. Outros and os refer to that amount.')
   h=next((t for t in reversed(tokens[:i-2]) if t['text'].lower()=='devolvo'),None) if following=='amanhã' else next((t for t in tokens[i+1:] if t['text'].lower()=='manda'),None)
   if h:
    z.update(dependency='obj',head_start=h['start'])
    for j in (i-2,i-1):tokens[j].update(head_start=z['start'],dependency='det')
    reasons.add('The two determiners in os outros modify the numeral representing the amount.')
  if w=='juntos' and prev=='compras' and 'Temos feito as compras juntos.' in s:
   fix('junto','ADJ',dict(Number='Plur',Gender='Masc'),'Juntos describes the people doing the shopping together, with nós understood from temos.')
   head=next(t for t in tokens if t['text']=='feito')
   z.update(dependency='xcomp',head_start=head['start'])
  if w=='juntas' and prev=='internet' and 'nas duas turmas da internet' in s:
   fix('junto','ADJ',dict(Number='Plur',Gender='Fem'),'Juntas refers to the two classes considered together, so it agrees with turmas.')
   z.update(dependency='amod',head_start=next(t for t in reversed(tokens[:i]) if t['text']=='turmas')['start'])

  if w in ('outros','outras') and following in ('pediram','chegaram','trabalham','disseram','ficaram'):
   fix('outro','PRON',dict(PronType='Ind',Number='Plur',Gender='Fem' if w=='outras' else 'Masc'),'Outros or outras stands for other members of the previously mentioned group. It is the plural subject in this clause.')
  if w=='juntas' and prev=='foto' and re.search(r'(a ficha|a conta) e (a|uma) foto juntas',s.lower()):
   fix('junto','ADJ',dict(Gender='Fem',Number='Plur'),'Juntas describes the pair of items sent in a single message. Both nouns are feminine, so the adjective is feminine plural.')
  if w=='maiores' and prev in ('duas','dois','três','cômodas') and (prev=='cômodas' or tokens[i-2]['text'].lower() in ('as','os')) and 'maiores de idade' not in s:
   fix('maior','ADJ',dict(Gender='Fem' if prev=='cômodas' or tokens[i-2]['text'].lower()=='as' else 'Masc',Number='Plur',Degree='Cmp'),'Maiores compares the size of the items. Use the comparative citation maior in the plural. The preceding noun or article shows which items are meant.')
 if v=='a2' and w=='prevista' and prev in ('jornada','data') and following in ('de','mudou'):
  fix('previsto','ADJ',dict(Gender='Fem',Number='Sing'),'Prevista gives a planned date or working day. It describes the feminine noun immediately before it.')
  z.update(dependency='amod',head_start=tokens[i-1]['start'])
 if v=='a2' and w=='jornada' and following=='prevista':
  fix('jornada','NOUN',dict(Gender='Fem',Number='Sing'),'The heading states how long each workday is. Jornada is the noun for this workday.')

 if v=='b1':
  if w=='mensagens' and s.startswith('Site da empresa'):
   fix('mensagem','NOUN',dict(Gender='Fem',Number='Plur'),'Mensagens is a plural heading for the messages exchanged with the company.')
  if w in ('entregadora','porteira','vizinha') and following in ('—','da') and z['text'][0].isupper():
   fix(dict(porteira='porteiro',entregadora='entregador',vizinha='vizinho')[w],'NOUN',dict(Gender='Fem',Number='Sing'),'This label identifies the speaker with a feminine person noun. The citation uses the masculine member of the pair.')
  if w=='neta' and 'dona Lúcia' in s:
   fix('neto','NOUN',dict(Gender='Fem',Number='Sing'),'Neta is the granddaughter in the family account. Preserve feminine agreement with a.')
  if w=='sozinha' and prev=='carregar':
   fix('sozinho','ADJ',dict(Gender='Fem',Number='Sing'),'Sozinha describes the woman who would have to carry the item without help.')
  if w=='nova' and (prev in ('pela','a') and (following in ('.','?') or 'ponte' in s.lower()) or prev=='mais' and 'Vale para o Parque' in s):
   fix('novo','ADJ',dict(Gender='Fem',Number='Sing'),'Nova stands for the omitted feminine noun in a contrast between two bridges or two children.')
  if w=='máxima' and prev=='lotação':
   fix('máximo','ADJ',dict(Gender='Fem',Number='Sing'),'The feminine adjective máxima specifies the allowable limit on passenger numbers.')
  if w=='queimada' and prev=='tá':
   fix('queimado','ADJ',dict(Gender='Fem',Number='Sing'),'The caller asks if a lamp is burned out. This describes the state of the bulb.')
  if w=='acesa' and prev=='tava':
   fix('aceso','ADJ',dict(Gender='Fem',Number='Sing'),'Acesa describes the state of the light and agrees with a luz.')
  if w=='amarela' and prev=='adesiva':
   fix('amarelo','ADJ',dict(Gender='Fem',Number='Sing'),'The color adjective modifies fita. Both adjectives have the feminine singular ending.')
  if w=='mesma' and prev=='eu' and following=='coloquei':
   fix('mesmo','ADJ',dict(Gender='Fem',Number='Sing'),'Eu mesma emphasizes that the woman herself put the tape on the bicycle.')
  if w=='nova' and prev=='pela' and following=='às' and 'também usa a velha' in s:
   fix('novo','ADJ',dict(Gender='Fem',Number='Sing'),'A speaker contrasts a drive across the new bridge with the bus crossing the old one. Both nouns are omitted.')
  if w=='suja' and prev=='toda' and following=='de':
   fix('sujo','ADJ',dict(Gender='Fem',Number='Sing'),'Suja describes the condition of Vera’s hand, a mão, with chocolate on it.')
  if w=='normas' and following=='da' and 'Normas da praça' in s:
   fix('norma','NOUN',dict(Gender='Fem',Number='Plur'),'The heading names the rules for the square. Normas is the plural of norma.')
  if w in ('permitida','permitido','permitidas','permitidos','proibida','proibido','proibidas','proibidos') and prev in ('é','são') and following in ('a','o','visitas','alimentos','fotos','cães','animais') and any(q in s for q in ('uso de','circulação de','entrada de','visitas','alimentos','fotos','cães','animais')):
   stem=w.rstrip('s')
   fix(stem[:-1]+'o','ADJ',dict(Gender='Fem' if stem.endswith('a') else 'Masc',Number='Plur' if w.endswith('s') else 'Sing'),'In this public notice permitted or prohibited is a standing restriction. The predicative adjective agrees with the following noun. Ser is the copula.')
   for child in tokens:
    if child['head_start']==z['start']:
     if child['dependency']=='aux:pass' and child['lemma']=='ser':child['dependency']='cop'
     if child['dependency']=='nsubj:pass':child['dependency']='nsubj'
 if v=='b1':
  if w=='salada' and prev=='a' and following=='ficou':
   fix('salada','NOUN',dict(Gender='Fem',Number='Sing'),'Salada names the dish that turned out too sour. It is the subject of ficou, with the article a.')
  if w=='consigo' and following=='voltar' and prev=='se':
   fix('conseguir','VERB',dict(Mood='Ind',Person='1',Number='Sing',Tense='Pres',VerbForm='Fin'),'Consigo is the first person of conseguir governing voltar, in an indirect question about whether the speaker can get back to the list.')
  if w=='engenheira' and prev in ('a','à','da','pela','uma','com'):
   fix('engenheiro','NOUN',dict(Gender='Fem',Number='Sing'),'The profession is engenheiro. Here the woman who is responsible for assessing the proposal is referred to as engenheira.')
  if w=='boas' and prev=='estão' and 'duas ficam debaixo da escada' in s:
   fix('bom','ADJ',dict(Number='Plur',Gender='Fem'),'Boas describes the usable condition of the two remaining tables. The citation form of the adjective is bom.')
  if w=='elas' and prev=='a' and 'tivemos acesso a elas' in s:
   fix('eles','PRON',dict(Number='Plur',Gender='Fem',Person='3',PronType='Prs'),'Elas stands for reclamações in the phrase acesso a elas, the feminine form of the plural personal pronoun.')
  if w=='chamadas' and following=='perdidas':
   fix('chamada','NOUN',dict(Gender='Fem',Number='Plur'),'Phone calls left unanswered are chamadas perdidas. Chamadas is the feminine plural noun counted here.')
  if w=='perdidas' and prev=='chamadas':
   fix('perdido','ADJ',dict(Gender='Fem',Number='Plur'),'Perdidas modifies chamadas in the phone log. This is the feminine plural adjective in the term for missed calls.')
   z.update(dependency='amod',head_start=tokens[i-1]['start'])
  if w=='ocupadas' and prev=='estão' and 'as doze vagas para os alunos estão ocupadas' in s:
   fix('ocupado','ADJ',dict(Number='Plur',Gender='Fem'),'The twelve places are taken. Ocupadas is a plural predicate whose subject is vagas. The intervening phrase para os alunos identifies who the places are for.')
   tokens[i-5].update(dependency='nsubj',head_start=z['start'])
  if w=='secas' and prev=='estavam' and 'estavam secas quando eu saí' in s:
   fix('seco','ADJ',dict(Number='Plur',Gender='Fem'),'The towels on the line had already dried. Secas describes their state with an understood feminine plural subject and estavam as copula.')
   z.update(dependency='ROOT',head_start=z['start'])
   tokens[i-1].update(dependency='cop',head_start=z['start'])
   for t in tokens[i-2:i]+tokens[i+1:]:
    if t['head_start']==tokens[i-1]['start']:t.update(head_start=z['start'])
  if w in ('juntas','juntos') and prev in ('turmas','grupos','livros') and tokens[i-2]['text'].lower() in ('duas','dois','três'):
   fix('junto','ADJ',dict(Number='Plur',Gender='Fem' if prev=='turmas' else 'Masc'),'The total is for the groups or objects taken together. The adjective after the counted noun agrees with it in gender and number.')
  if w=='baratas' and prev=='mais' and 'as duas mais baratas' in s:
   fix('barato','ADJ',dict(Number='Plur',Gender='Fem'),'The two chairs with the lowest price are the feminine plural referents of baratas, from barato.')
  if w=='quantas' and following=='de' and 'Quantas de fato ficaram até o fim?' in s:
   fix('quanto','PRON',dict(Number='Plur',Gender='Fem',PronType='Int'),'Quantas asks for the number of people who stayed. It refers back to pessoas and is the subject of ficaram.')
   z.update(head_start=next(t for t in tokens[i+1:] if t['text']=='ficaram')['start'],dependency='nsubj')
  if w=='sozinha' and following=='eu' and s.startswith('Sozinha eu só carrego'):
   fix('sozinho','ADJ',dict(Gender='Fem',Number='Sing'),'Lia is describing how much she can carry without help. Sozinha agrees with the speaker.')
  if w=='milhares' and following=='de' and 'Milhares de casas' in s:
   fix('milhar','NOUN',dict(Number='Plur',Gender='Masc'),'Milhares is the common plural counting noun in milhares de casas, the subject of ficaram.')
  if w=='estreita' and prev=='mais' and 'parte mais estreita' in s:
   fix('estreito','ADJ',dict(Number='Sing',Gender='Fem'),'Estreita describes the narrow part of the beach. It agrees with parte and is modified by mais.')
  if w=='seca' and prev=='tava' and 'areia tava seca' in s:
   fix('seco','ADJ',dict(Number='Sing',Gender='Fem'),'Seca is the state of the sand yesterday. It is the feminine adjective seco after informal tava.')
  if w=='caseira' and prev=='a' and following=='tá':
   fix('caseiro','NOUN',dict(Number='Sing',Gender='Fem'),'A caseira is the woman who looks after the property. It is the feminine occupational noun based on caseiro.')
  if w=='apertada' and prev=='tá' and 'aquela bota que usou' in s:
   fix('apertado','ADJ',dict(Number='Sing',Gender='Fem'),'The boot no longer fits. Apertada is its quality after tá, with bota understood from the previous question.')
  if w=='confirmadas' and prev=='vagas':
   fix('confirmado','ADJ',dict(Number='Plur',Gender='Fem'),'The label describes the current status of the two places. Confirmadas is feminine plural with vagas.')
   z.update(head_start=tokens[i-1]['start'],dependency='amod')
  if w in ('permitido','permitida') and prev=='é' and 'A entrada pela trilha é permitida contanto que' in s:
   fix('permitido','ADJ',dict(Number='Sing',Gender='Fem' if w=='permitida' else 'Masc'),'The sign states the standing conditions for entry and for photography. Permitida describes entrada. Permitido applies to the activity of taking pictures.')
   for child in tokens:
    if child['head_start']==z['start']:
     if child['dependency']=='aux:pass' and child['lemma']=='ser':child['dependency']='cop'
     if child['dependency']=='nsubj:pass':child['dependency']='nsubj'
  if w=='toda' and following=='comida':
   fix('todo','DET',dict(Number='Sing',Gender='Fem',PronType='Tot'),'Toda modifies comida. This restriction covers all food on sale.')
  if w=='bombeira' and prev=='a' and following=='já':
   fix('bombeiro','NOUN',dict(Number='Sing',Gender='Fem'),'A bombeira is the woman from the fire service. The occupation is listed under bombeiro.')
  if w=='aquela' and following=='foto' and 'Aquela foto é de março do ano passado.' in s:
   fix('aquele','DET',dict(Number='Sing',Gender='Fem',PronType='Dem'),'Aquela points to the old picture and is the feminine singular demonstrative before foto.')
  if w=='sozinha' and prev=='andar' and 'a pessoa não conseguir andar sozinha' in s:
   fix('sozinho','ADJ',dict(Number='Sing',Gender='Fem'),'Sozinha describes the person walking without assistance. It agrees with pessoa.')
  if w=='desastres' and following=='como':
   fix('desastre','NOUN',dict(Number='Plur',Gender='Masc'),'Desastres here names events such as an earthquake. The singular is desastre.')
 if v=='a2' and w=='placas' and 'Uma lata pequena de branco já dá pras placas' in s:
  fix('placa','NOUN',dict(Number='Plur',Gender='Fem'),'Placas are the signs for the school garden, in the phrase pras placas after the amount of paint.')
 if v=='b1':
  if w=='produtora' and 'Quem é a produtora desse tomate?' in s:
   fix('produtor','NOUN',dict(Number='Sing',Gender='Fem'),'A produtora is the woman producing these tomatoes, the feminine form of the occupational noun produtor.')
  if w=='agricultora' and 'Restaurante da Praça' in s:
   fix('agricultor','NOUN',dict(Number='Sing',Gender='Fem'),'The order identifies the woman who grows the crop. Agricultora is the feminine of agricultor.')
  if w=='branca' and s.startswith('Branca pro sítio'):
   fix('branco','ADJ',dict(Number='Sing',Gender='Fem'),'The white label is for the sítio and the green label for the farm. Branca agrees with the implicit etiqueta.')
 if v=='b1':
  if w=='aquela' and following=='pescadora':
   fix('aquele','DET',dict(Number='Sing',Gender='Fem',PronType='Dem'),'Aquela is a demonstrative modifying pescadora. It is the feminine singular of aquele.')
  if w=='pescadora' and prev=='aquela':
   fix('pescador','NOUN',dict(Number='Sing',Gender='Fem'),'Pescadora names the woman who taught the speaker to fish. The paired noun is cited as pescador.')
  if w=='proibida' and ('A pesca tá proibida' in s or 'fica proibida a pesca' in s):
   fix('proibido','ADJ',dict(Number='Sing',Gender='Fem'),'The fishing restriction describes what is off limits in this period. Proibida agrees with pesca after the connecting verb tá or fica. No act by an authority is being narrated.')
  if w=='máxima' and prev=='quantidade':
   fix('máximo','ADJ',dict(Number='Sing',Gender='Fem'),'Máxima specifies the permitted limit on quantidade. This is an agreed limit, not a comparison of large objects.')
  if z['text']=='Alunos' and 'Alunos economizam metade' in s:
   fix('aluno','NOUN',dict(Number='Plur',Gender='Masc'),'Alunos is capitalized at the start of the proposed headline. It refers to students at the school.')
 if v=='b1':
  if w=='quadrados' and prev=='metros':
   fix('quadrado','ADJ',dict(Number='Plur',Gender='Masc'),'Quadrados is the plural of quadrado modifying metros in the unit of area.')
  if w in ('metro','metros') and following in ('quadrado','quadrados'):
   fix('metro','NOUN',dict(Number='Plur' if w=='metros' else 'Sing',Gender='Masc'),'This is the measurement noun metro in the expression for an area. The singular and plural have the same lemma.')
  if w=='catadora' and prev=='a':
   fix('catador','NOUN',dict(Number='Sing',Gender='Fem'),'A catadora identifies the woman who collected materials here. The noun is paired with catador.')
  if z['text']=='Garrafas' and 'Garrafas com água devem' in s:
   fix('garrafa','NOUN',dict(Number='Plur',Gender='Fem'),'Garrafas starts the last sentence of the collection instructions. It refers to bottles, with lemma garrafa.')
  if w=='fechada' and prev=='bem' and 'seja de plástico' in s:
   fix('fechado','ADJ',dict(Number='Sing',Gender='Fem'),'Esteja bem fechada describes a required property of the bottle, that it be tightly closed. Fechada agrees with garrafa.')
 if v=='b1':
  people_terms={
   'orientadora':('orientador','the adviser guiding the research'),
   'formanda':('formando','the graduating student who is expected at the ceremony'),
   'estagiária':('estagiário','the person working as an intern'),
   'supervisora':('supervisor','the person overseeing the placement'),
   'empresária':('empresário','the person running the business'),
   'sócia':('sócio','the partner with a stake in the business'),
  }
  if w in people_terms and z['pos']=='NOUN':
   lemma,meaning=people_terms[w]
   fix(lemma,'NOUN',dict(Number='Sing',Gender='Fem'),z['text']+' denotes '+meaning+'. Its feminine ending identifies the person. The library lists this form with '+lemma+'.')
  if w=='autônoma' and prev=='como' and 'trabalha' in s:
   fix('autônomo','NOUN',dict(Number='Sing',Gender='Fem'),'After trabalha como, autônoma names the professional category of the woman working on her own account.')
  if w in ('quantas','quantos') and following in ('vagas','empregados'):
   fix('quanto','DET',dict(Gender='Fem' if w=='quantas' else 'Masc',Number='Plur',PronType='Int'),'This question asks for the number of '+following+'. The question word is a plural form of quanto with the gender of the item counted.')
  if w=='empregados' and prev=='quantos':
   fix('empregado','NOUN',dict(Number='Plur',Gender='Masc'),'Quantos empregados counts employees of the company. Empregados is a plural noun governed by the quantity question.')
  if w=='mínimos' and prev=='salários':
   fix('mínimo','ADJ',dict(Number='Plur',Gender='Masc'),'The payment is stated in multiples of the minimum wage. Mínimos is the agreeing plural of mínimo within salários mínimos.')
  if w=='valores' and following=='descontados':
   fix('valor','NOUN',dict(Number='Plur',Gender='Masc'),'Valores starts the payslip heading for the amounts deducted. It is the plural of valor.')
  if w=='dados' and prev=='quais' and following=='foram':
   fix('dado','NOUN',dict(Number='Plur',Gender='Masc'),'Quais dados asks which figures were used to calculate a deduction. Dados refers to the information used in the calculation.')
  if w=='encomendas' and prev=='aceitamos':
   fix('encomenda','NOUN',dict(Number='Plur',Gender='Fem'),'After aceitamos, encomendas denotes orders for goods. The plural is formed by adding s to encomenda.')
  if w in ('aprovado','aprovada') and prev in ('estou','está') and s in ('Já estou aprovada? Ainda falta a confirmação da aprovação.','Meu irmão já está aprovado.'):
   fix('aprovado','ADJ',dict(Number='Sing',Gender='Fem' if w=='aprovada' else 'Masc'),'Estar and the agreeing adjective report the current pass status. No evaluation event or agent is described.')
 if v=='b1':
  if s=='Quero me formar este ano.' and w=='me' and following=='formar':
   fix('eu','PRON',dict(Person='1',Number='Sing'),'Me identifies the speaker as the person graduating. It is the pronominal component of formar-se, not a recipient of an object.')
   if z['dependency']!='expl:pv':
    z['dependency']='expl:pv'
    reasons.add('The attached pronoun in me formar belongs to the pronominal verb for graduating.')
  if 'Para se candidatar à vaga, é preciso' in s:
   if w=='se' and prev=='para' and following=='candidatar':
    fix('se','PRON',dict(Person='3'),'The application instruction uses the pronominal infinitive candidatar-se. Se belongs to that verb and has no independent subject role.')
    z['dependency']='expl:pv'
   if w=='candidatar' and prev=='se':
    fix('candidatar','VERB',dict(VerbForm='Inf'),'The preposition para introduces the purpose infinitive se candidatar. There is no future condition in this instruction.')
   if w=='vaga' and prev=='à' and tokens[i-2]['text']=='candidatar' and z['dependency']=='obj':
    z['dependency']='obl'
    reasons.add('À vaga is the prepositional complement of candidatar-se a.')
  if w=='mínimo' and prev=='pedido' and following=='é':
   fix('mínimo','ADJ',dict(Gender='Masc',Number='Sing'),'Mínimo modifies pedido to identify the smallest accepted order.')
  if w=='confirmada' and prev=='entrega' and 'célula B5' in s:
   fix('confirmado','ADJ',dict(Gender='Fem',Number='Sing'),'Nova entrega confirmada is the row status. Confirmada describes the delivery and agrees with entrega.')
   if z['dependency']=='acl':z['dependency']='amod'
  if w=='contadora' and z['pos']=='NOUN':
   fix('contador','NOUN',dict(Gender='Fem',Number='Sing'),'Contadora is the accountant who reviews the figures, the feminine form paired with contador.')
  if w=='bolsas' and 'cinquenta bolsas' in s and prev=='cinquenta':
   fix('bolsa','NOUN',dict(Gender='Fem',Number='Plur'),'Bolsas after the number counts bags sold by the workshop. It is the plural of bolsa.')
 if v=='b1' and w=='mínima' and prev=='quantidade':
  fix('mínimo','ADJ',dict(Gender='Fem',Number='Sing'),'Quantidade mínima is a minimum order threshold. Mínima is the feminine singular of mínimo here, not a general description of a small quantity.')
 if v in ('a2','b1'):
  if w in ('couve','couves') and (prev in ('a','de','da','tem','uma','essa','as') or s.startswith('Couve')):
   fix('couve','NOUN',dict(Gender='Fem',Number='Sing' if w=='couve' else 'Plur'),'Couve refers to the leafy vegetable sold in bunches. In the availability question it names what is for sale.')
  if w=='abacaxis':
   fix('abacaxi','NOUN',dict(Gender='Masc',Number='Plur'),'Abacaxis counts individual pineapples at the stall. The singular form ends in i.')
 if v=='b1':
  if w=='paradas' and prev=='três' and following=='no':
   fix('parada','NOUN',dict(Gender='Fem',Number='Plur'),'Três paradas counts the remaining stops along the route. The bus will stop to let people on.')
  if w in ('quantas','quantos') and following in ('perguntas','vezes','entrevistados'):
   fix('quanto','DET',dict(Gender='Fem' if w=='quantas' else 'Masc',Number='Plur',PronType='Int'),'This question requests a count. The interrogative determiner agrees with '+following+' in the plural.')
  if w=='entrevistados' and prev=='quantos':
   fix('entrevistado','NOUN',dict(Gender='Masc',Number='Plur'),'Quantos counts the people who answered. Entrevistados is the head noun here, with plural agreement.')
  if w=='aberta' and 'A conversa é aberta ao público.' in s and s[:z['start']].endswith('A conversa é '):
   fix('aberto','ADJ',dict(Gender='Fem',Number='Sing'),'Aberta describes who may attend the discussion. The following activity has a separate restriction.')
  pairs={'neta':'neto','artesã':'artesão','autora':'autor','autoras':'autor','arquiteta':'arquiteto','fotógrafa':'fotógrafo','compositora':'compositor','cantora':'cantor','cantoras':'cantor','compositoras':'compositor'}
  if w in pairs and z['pos']=='NOUN':
   fix(pairs[w],'NOUN',dict(Number='Plur' if w.endswith('s') else 'Sing',Gender='Fem'),z['text']+' names a person in this context. Keep the feminine form and number under the citation '+pairs[w]+'.')
  if w in ('áspera','lisa','lisas') and (prev in ('é','são') and ('textura' in s or 'parte de baixo' in s.lower() or 'Por dentro' in s)):
   fix('áspero' if w=='áspera' else 'liso','ADJ',dict(Gender='Fem',Number='Plur' if w=='lisas' else 'Sing'),'The adjective after ser describes the physical texture of the ceramics. It agrees with the feminine noun under discussion.')
  if w=='fechada' and prev=='porta' and 'com a porta fechada' in s:
   fix('fechado','ADJ',dict(Gender='Fem',Number='Sing'),'In com a porta fechada, the adjective describes the state of the door during the sound check.')
  if w=='elas' and prev in ('vi','encontrei'):
   fix('eles','PRON',dict(Gender='Fem',Number='Plur',Person='3',PronType='Prs'),'Elas refers back to the two women as a full object pronoun in informal Brazilian speech. Keep the feminine plural under the citation eles.')
  if w=='primeira' and 'duas fotos da feira' in s and prev in ('na','a'):
   fix('primeiro','ADJ',dict(Gender='Fem',Number='Sing',NumType='Ord'),'Primeira picks out the first photo of two. It agrees with the understood noun foto.')
  if w=='completas' and prev=='falas':
   fix('completo','ADJ',dict(Gender='Fem',Number='Plur'),'Completas agrees with falas and indicates that both contributions will appear in full.')
  if w=='juntas' and prev=='falas':
   fix('junto','ADJ',dict(Gender='Fem',Number='Plur'),'The quoted length is for the two contributions together. Juntas agrees with falas. Duram is the finite verb.')
 if v=='a2' and w=='síndica' and prev=='a' and 'falar com' in s:
  fix('síndico','NOUN',dict(Gender='Fem',Number='Sing'),'Síndica is the woman who manages the condominium. Keep her gender and link the form to its citation síndico.')
 if v=='b1' and w=='sozinha' and 'cada pessoa aprende' in s:
  fix('sozinho','ADJ',dict(Gender='Fem',Number='Sing'),'Sozinha refers to each person acting alone and agrees with pessoa. It is the feminine singular of sozinho.')
 if v=='b1':
  readings={
   'pedido':(following=='426','pedido','Masc','the order reference in the heading'),
   'placa':(prev=='tem' and following=='com','placa','Fem','a sign with the name of the restaurant'),
   'gasolina':(prev=='temos','gasolina','Fem','fuel in stock at the service station'),
   'endereço':(prev=='que' and following=='você','endereço','Masc','the address provided when the request was made'),
   'poste':(following=='oito' and prev=='o','poste','Masc','a numbered lamp post that serves as a landmark'),
   'postes':(prev=='nem' and following=='como','poste','Masc','the poles alongside trees in a list of potential supports'),
   'ave':(prev=='que' and following=='é','ave','Fem','the bird the speaker is trying to identify'),
   'bicho':(prev=='que' and following=='fez','bicho','Masc','the animal being asked about'),
   'tartaruga':(prev=='tem' and following=='nessa','tartaruga','Fem','the animal a visitor asks about on the beach'),
   'geada':(prev in ('teve','de') and ('serra' in s or 'granizo' in s),'geada','Fem','the weather condition, frost, in a report or forecast'),
   'granizo':(prev=='caiu','granizo','Masc','hail falling in the afternoon'),
   'milho':(prev=='tem' and following=='pra','milho','Masc','corn available to serve the group'),
   'proposta':(following=='de' and 'Proposta de manchete' in s,'proposta','Fem','the suggested headline in an editorial note'),
   'repasse':(prev=='outro' and following=='neste','repasse','Masc','a transfer of funds between organizations'),
   'sorvetes':(prev=='quantos','sorvete','Masc','the ice creams counted in the sales record'),
   'litros':(prev=='quinhentos','litro','Masc','liters of water in the capacity measurement'),
   'móveis':(prev=='buscar','móvel','Masc','furniture ready for collection'),
  }
  if w in readings:
   apply,base,gender,description=readings[w]
   if apply:
    fix(base,'NOUN',dict(Gender=gender,Number='Plur' if w in ('postes','sorvetes','litros','móveis') else 'Sing'),'Here '+w+' is a noun referring to '+description+'.')
  if w in ('gêmeos','gêmeas') and prev in ('são','as','os'):
   fix('gêmeo','NOUN',dict(Gender='Fem' if w=='gêmeas' else 'Masc',Number='Plur'),'Gêmeos and gêmeas name twins. The noun identifies the pair, with the gender of the people being discussed.')

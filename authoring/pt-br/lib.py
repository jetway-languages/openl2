import unicodedata
from common import *
def slug(t):
 return re.sub('[^a-z0-9]+','-',unicodedata.normalize('NFKD',t.lower()).encode('ascii','ignore').decode()).strip('-')
ops=[]; forms={}; allforms={}; skills={}; ids={}
for row in (Path(os.environ.get('LIB_SOURCE',S))/'lex').read_text().splitlines():
 if not row:continue
 terms,sense=row.split('|')
 tag=terms[0]
 pos=dict(zip('!#&+@*~%=^?','exp numeral preposition conjunction verb adjective adverb pronoun noun determiner interrogative'.split())).get(tag)
 if pos:terms=terms[1:]
 else:pos='noun'
 base,*variants=terms.split('/')
 name,_,custom=base.partition(':')
 bare=re.sub('^(o|a|os|as) ','',name) if pos=='noun' else name
 id=custom or slug(bare)
 assert id not in ids,id
 ids[id]=name
 op=dict(op='upsert_concept',id=id,text=name,sense=sense)
 if id in ('brasil','nordeste'):pos='proper_noun'
 if id in ('deixar-em-branco','fora-do-ar'):op.update(concept_set='Lexicon ('+id[0].upper()+')')
 if pos=='exp':op.update(kind='communicative_expression',concept_set='Fórmulas de interação')
 else:op.update(pos=pos)
 if id in ('azul','verde','vermelho','amarelo','branco','preto','marrom','roxo','cinza','rosa'):op.update(features=dict(closed_class='color'))
 if pos=='numeral':op.update(features=dict(closed_class='cardinal_number'))
 if bare.endswith('-feira') or bare in ['sábado','domingo']:op.update(features=dict(closed_class='weekday'))
 if bare in 'janeiro fevereiro março abril maio junho julho agosto setembro outubro novembro dezembro'.split():op.update(features=dict(closed_class='month'))
 ops.append(op)
 for f in [bare,*variants]:forms[f]=id
 allforms[id]=[bare,*variants]
for row in (Path(os.environ.get('LIB_SOURCE',S))/'skills').read_text().splitlines():
 if not row:continue
 id,typ,n,t,s,p,r,a,b,d,e=row.split('|')
 assert id not in ids,id
 item=dict(id=id,text=t,sense=s)
 if p:
  roles={k:v.replace('/','|') for k,v in (x.split('=',1) for x in r.split(';'))}
  item.update(pattern=({'any_of':[p+'; '+z+' -[advmod]-> a' for z in ('n','v')]} if id=='tem-local' else p.replace('/','|')),roles=roles,practice=a.split(),examples=dict(matches=[b,d],near_misses=e.split(';')))
 if ' ~~ ' in p:item['pattern']=dict(any_of=item['pattern'].split(' ~~ '))
 if id in ('esses-num','aqueles-num'):
  orig=item['pattern']
  item['pattern']=dict(any_of=[orig,'l -[det]-> d; l -[nummod]-> q; d < q; q < l','v -[nsubj]-> d; v -[nsubj]-> q; d < q; q << v'])
  item['roles'].update(l='<ADV, surface=aqui|aí|ali|lá>',v='<VERB, Number=Plur, VerbForm=Fin>')
  if id=='esses-num':
   item['examples']['matches']+=['Eu prefiro esses três aqui.','Olha os nomes na sua lista. Esses três já saíram.']
   item['examples']['near_misses']+=['Esses homens chegaram.','Olha os nomes na sua lista. Esses três alunos já saíram.','Eu prefiro esses três cartazes aqui.','Eu prefiro essas duas aqui.']
  else:
   item['examples']['matches']+=['Prefiro aqueles quatro ali.','Eu quero aqueles dois lá.']
   item['examples']['near_misses']+=['Eu quero aqueles dois livros lá.','Aqueles três homens aqui precisam de ajuda.','Prefiro aqueles duas ali.']
 if id=='do':
  item['pattern']+='; ! p -[fixed]-> <PRON|SCONJ|ADV, surface=que>'
  item['examples']['near_misses']+=['O curso custa mais do que o livro.','Ele trabalha menos do que o colega.','A passagem é mais cara do que o almoço.']
  item['examples']['matches'].append('Vim do supermercado.')
 if id=='ao':
  item['roles']['n']=item['roles']['n'].replace('Number=Sing','Number=Sing, surface!=lado|longo')
  item['examples']['near_misses']+=['Ao lado do hotel fica o banco.','Ao longo do dia, choveu.','Ao entrar, chame o gerente.']
  item['examples']['matches'].append('Vou ao novo restaurante.')
 if id in {'fut-ar','fut-er','fut-ir','fut-nos','fut-voces'}:
  item['roles']['v']=item['roles']['v'][:-1]+', lemma!=caber|dar|dizer|estar|fazer|haver|ir|manter|poder|pôr|querer|saber|ser|ter|trazer|ver|vir|obter|conter|rever|prever|intervir|refazer|desfazer|satisfazer>'
 if id in {'fut-ar','fut-er','fut-ir','fut-nos','fut-voces','condicao','quando-fut','se-final','quando-fim','se-nao','assim-que','logo-que','depois-que-fut','sempre-que','enquanto-fut','quem-fut'}:
  item['roles']['v']=item['roles']['v'][:-1]+', form_regex!=/^(?:(?:caber|dar|dizer|estar|fazer|haver|ir|manter|poder|querer|saber|ser|ter|trazer|ver|obter|conter|rever|prever|intervir|refazer|desfazer|satisfazer)(?:mos|em)?|\\w+(?:ai|ui)rem)$/>' 
 if id=="fut-voces":
  item['roles']['v']=item['roles']['v'].replace('-ir:+irem','-ir:+irem|-air:+aírem|-uir:+uírem')
  item['examples']['near_misses']+=['Quando eles fazerem a entrega, eu pago.','Quando eles verem o preço, vão desistir.','Se eles sairem, eu aviso.','Para eles fazerem isso, vou ajudar.','Se vocês virem a Bia, avisem.']
  item['examples']['matches']+=['Quando vocês saírem, me avisem.','Quando eles lerem a carta, eu explico.']
 if id=='fut-nos':
  item['examples']['near_misses']+=['Quando nós vermos o preço, vamos decidir.','Quando nós fazermos o curso, vamos viajar.']
 if id in ('quero-me-inf','precisa-se-inf','vou-me-inf','vai-se-inf'):
  role='i' if id in ('quero-me-inf','precisa-se-inf') else 'v'
  item['roles'][role]=item['roles'][role].replace('vacinar>','vacinar|organizar|concentrar|apressar|arrepender|comprometer|adaptar|acostumar|importar>')
  # Require the actual clitic. A following if-clause or a different person cannot supply it.
  before,after={'quero-me-inf':('Quero me organizar.','Não quero me arrepender.'),'precisa-se-inf':('Você precisa se organizar com antecedência.','Ela precisa se concentrar.'),'vou-me-inf':('Eu vou me organizar.','Eu vou me concentrar.'),'vai-se-inf':('Ela vai se organizar.','Você vai se comprometer?')}[id]
  item['examples']['matches']+=[before,after]
  item['examples']['near_misses']+=['Você precisa me organizar.', 'Eu vou te apressar.', 'Ela vai me comprometer.', 'Quero organizar a festa.', 'Ela quer saber se você vai.']
 if id=='do-que':
  item['roles'].update(n='<NOUN|PROPN|PRON|ADJ>')
  item['pattern']=item['pattern'].replace('obl|ccomp|advcl','obl|ccomp|advcl|nmod')
  item['practice']=['d','q']
  item['examples']['matches']+=['Esse carro é mais caro do que o outro.','A viagem é mais longa do que o curso.','Este curso é menos difícil do que o outro.','O curso é menos caro do que a viagem.']
  item['examples']['near_misses']+=['O curso custa mais do que a viagem.','Este curso é menos difícil que o outro.','O curso é mais caro do que eu pensava.']
 if id=='quando-fut':
  item['examples']['near_misses']+=['Quando eles fazerem a entrega, eu pago.','Quando nós vermos o preço, vamos decidir.']
 if id=='condicao':
  item['examples']['near_misses']+=['Se eles sairem, eu aviso.','Se eles verem a Bia, eu ligo.']
 if id=='dizer-instrucao':
  item['pattern']=dict(any_of=[item['pattern'],item['pattern'].replace('i -[mark]-> p','s -[case]-> p')])
 if id in ('foi-quem','foi-que'):
  item['pattern']=dict(any_of=[item['pattern'],item['pattern'].replace('s -[cop]-> a','a -[nsubj]-> s')])
 if id=='tem-local':
  item['text']='tem <algo> <lugar>'
  item['sense']='perguntar com tem sem possuidor expresso se algo existe aqui ou em determinado lugar'
  item['roles'].update(l='<NOUN, lemma=quarto|banheiro|sala|cozinha|geladeira|garagem|elevador|casa|prédio|hotel|apartamento|recepção|pousada|loja|padaria|praça|rua|bairro|cidade|centro|parque|mercado|supermercado|farmácia|hospital|clínica|posto|restaurante|bar|banco|shopping|escola|biblioteca|universidade|faculdade|museu|estação|terminal|rodoviária|aeroporto|praia|ônibus|trem|avião>',p='<ADP, surface=na|no|nas|nos|em>')
  item['pattern']['any_of']+=['v -[obj]-> n; '+edge+'; l -[case]-> p; v << n; n < p; p << l; ! v -[nsubj]-> _' for edge in ('v -[obl]-> l','n -[nmod]-> l')]
  item['examples']['matches']+=['Tem sabonete no quarto?', 'Tem água na geladeira?', 'Tem alguma farmácia no bairro?', 'Tem lugar na garagem?']
  item['examples']['near_misses']+=['Você tem água na geladeira?', 'O hotel tem uma loja na garagem.', 'Tem desconto no Pix?', 'Tem reunião na segunda?', 'Você tem o endereço?', 'Tem que sair agora.', 'Temos sabonete no quarto.']
 if id=="fazia-que":
  item["pattern"]=dict(any_of=[item["pattern"],"v -[obj]-> n; n -[nummod]-> a; v < a; a < n; n < q; q << b; n -[acl:relcl]-> b; b -[obj]-> q"])
 if id in ('os-meus','as-minhas','os-seus','as-suas'):
  item['pattern']=dict(any_of=[item['pattern'],'d -[det]-> a; d -[cc]-> c; a < d; c < a'])
  item['roles'].update(c='e')
  item['examples']['matches']+=['E '+id.replace('-',' ')+'?']
  item['examples']['near_misses']+=['E '+id.replace('-',' ')+(' canetas?' if id.startswith('as') else ' livros?')]
 if id in ('direito-ao','direito-a-crase'):
  item['roles'].update(t='<VERB, lemma=ter>')
  item['pattern']=dict(any_of=[item['pattern'],item['pattern'].replace('n -[nmod]-> m','t -[obj]-> n; t -[obl|iobj]-> m; t < n')])
 if id in ('mais-de-quantia','menos-de-quantia','cerca-de'):
  item['pattern']=dict(any_of=[subj+' -[advmod]-> a; '+case+'; n -[nummod]-> q; a < p; p < q; q < n' for subj in ('n','q') for case in ('a -[fixed|dep]-> p','n -[case]-> p')])
 if id in ('plural-grupo-fem','plural-profissao-fem'):
  item['pattern']=dict(any_of=[item['pattern'],'n -[case]-> c; c < n'])
  item['roles'].update(c='<ADP, surface=das|às|nas|pelas>')
  item['examples']['matches'].append('A primeira fileira é das alunas.' if id=='plural-grupo-fem' else 'A mesa é das professoras.')
  item['examples']['near_misses'].append('A mesa é das escolas.')
 if id=='os-outros':item['examples']['matches']+=['Levo esses ou os outros?']
 if id=='acesso-a-crase':item['examples']['matches']+=['Tenho acesso à aula.']
 if id=='como-e-que':
  item['pattern']=dict(any_of=[branch+'; q < e; e < c; c << v' for branch in (
   'v -[advmod]-> q; v -[discourse]-> e; v -[mark]-> c',
   'q -[csubj]-> v; v -[discourse]-> e; e -[fixed]-> c',
   'q -[cop]-> e; q -[csubj]-> v; v -[mark]-> c',
   'e -[advmod]-> q; e -[ccomp]-> v; v -[mark]-> c',
  )])
  item['examples']['matches']+=['Como é que eu entro?', 'Como é que isso funciona?', 'Como é que a gente abre a porta?', 'Como é que eu faço pra ver a de hoje?']
  item['examples']['near_misses']+=['Como foi que ela chegou?', 'Como eu faço pra entrar?', 'Ele sabe que eu entro.', 'Como é que eu entrar?']
 if id=='sao-adj-pl':
  item['roles']['v']=item['roles']['v'].replace('são|eram|foram','são|eram|foram|sejam')
  item['pattern']=dict(any_of=[item['pattern']+'; n.Gender == a.Gender','a -[nsubj]-> g; a -[cop]-> v; g << v; v < a; g.Gender == a.Gender'])
  item['roles'].update(g='<PRON, Number=Plur, surface=todos|todas|elas|eles|algumas|alguns>')
  item['examples']['matches']+=['Espero que todos sejam pontuais.', 'Espero que os meninos sejam felizes.']
  item['examples']['near_misses']+=['Espero que todos estejam felizes.', 'Espero que todos sejam boas.', 'Desejo que eles sejam professores.', 'As casas são bonitos.', 'Eles são bonitas.']
  item['examples']['matches']+=['As quadras eram novas.', 'As salas eram grandes.']
  item['examples']['near_misses']+=['A sala era grande.', 'As camas estavam sujas.', 'As pessoas eram de Salvador.']
 if id=='sao-adj-par':
  item['examples']['matches']+=['A mesa e a cadeira eram pequenas.']
  item['examples']['near_misses'].append('A mesa e a cadeira estavam sujas.')
 if id=='elas-sujeito':
  item['pattern']=dict(any_of=[item['pattern'],'i -[nsubj]-> p; i -[aux]-> v; p < v; v < i'])
  item['roles'].update(i='<VERB, VerbForm=Inf|Ger>')
  item['examples']['matches']+=['Elas vão ficar aqui na varanda.', 'Elas estão trabalhando hoje.']
  item['examples']['near_misses']+=['Eles vão ficar aqui.', 'Ela vai ficar aqui.', 'Elas vai ficar aqui.']
  item['pattern']['any_of'].append('h -[nsubj]-> p; h -[cop]-> v; p < v')
  item['roles'].update(h='<NOUN|ADJ|ADV|PRON|PROPN>',neg='<ADV, surface=não>')
  item['pattern']['any_of']+=['h -[nsubj]-> p; h -[cop]-> v; h -[advmod]-> neg; p < neg; neg < v','v -[nsubj]-> p; v -[advmod]-> neg; p < neg; neg < v']
  item['examples']['matches']+=['Elas não estão nas listas.', 'Elas não estavam aqui.']
  item['examples']['near_misses']+=['Elas não está na sala.', 'Eles não estavam aqui.', 'Com elas não estou.']
  item['examples']['matches']+=['Elas estavam na quadra.', 'Elas são professoras.']
  item['examples']['near_misses']+=['Elas estava na sala.', 'Eles estavam na quadra.']
  item['pattern']['any_of']+=['v -[nsubj]-> p; v -[expl|obj]-> s; p < s; s < v','i -[nsubj]-> p; i -[aux]-> v; p << v; v < i']
  item['roles'].update(s='se',i='<VERB, VerbForm=Inf|Ger|Part>')
  item['examples']['matches']+=['Elas se conheceram na escola.', 'Elas se viam aos domingos.', 'Elas já tinham feito a compra.', 'Elas tinham feito duas reservas.']
  item['examples']['near_misses']+=['Elas se viu ontem.', 'Elas tinha feito a compra.', 'Eles já tinham feito a compra.']
 if id=='sao-adj-pl':
  item['examples']['matches']+=['Algumas são novas.', 'Alguns são grandes.']
  item['examples']['near_misses']+=['Alguns são novas.', 'Algumas são bonitos.']
 if id in ('as-maiores','os-maiores'):
  item['examples']['matches'].append('Quero as três maiores do grupo.' if id=='as-maiores' else 'Quero os três maiores do grupo.')
 if id=='todas-pro':
  item['roles'].update(p='<PRON|DET, Gender=Fem, Number=Plur, surface=todas>',g='<NOUN, Gender=Fem, Number=Plur>')
  item['pattern']=dict(any_of=[item['pattern'],'g -[appos]-> p; g << p; ! p -[det]-> _'])
  item['examples']['matches']+=['Tenho duas aulas, todas na segunda.', 'Duas alunas, todas na mesma sala.']
  item['examples']['near_misses']+=['Tenho duas aulas, todas as manhãs.', 'Duas alunas de todas as turmas.']
 if id=='adj-fp':
  item['pattern']=dict(any_of=[item['pattern'],'n -[amod]-> a; n -[nmod]-> o; n << o; o < a'])
  item['roles'].update(o='<NOUN>')
  item['examples']['matches']+=['As mesas de madeira novas.', 'As mesas de madeira pretas.']
  item['examples']['near_misses']+=['As mesas de madeira nova.', 'As mesas de madeira novos.', 'As casas de pedra branca.']
 if id=='juntos':
  item['pattern']=dict(any_of=[item['pattern'],'v -[xcomp]-> i; i -[advmod|xcomp|obl]-> a; v < i; i < a'])
  item['roles'].update(i='<VERB, VerbForm=Inf>')
  item['examples']['matches']+=['Eles querem trabalhar juntos?', 'Vocês podem estudar juntos?']
  item['examples']['near_misses']+=['Ele quer trabalhar sozinho.', 'Eles querem estudar.', 'Eles trabalham muito.']
  item['pattern']['any_of'].append('a -[cop]-> c; c < a')
  item['roles'].update(c='<VERB|AUX, Number=Plur>')
  item['examples']['matches']+=['Eles vão juntos.']
  item['examples']['near_misses']+=['Ele vai juntos.', 'Ela vai sozinha.']
  item['pattern']['any_of'].append('i -[advmod|xcomp]-> a; i -[aux]-> u; u < i; i << a')
  item['roles'].update(u='<AUX, Number=Plur, lemma=ir>')
  item['examples']['matches']+=['Eles vão morar juntos.', 'Vamos viajar juntos?']
  item['examples']['near_misses']+=['Ele vai morar sozinho.', 'Vou viajar juntos.', 'Vamos viajar amanhã.']
  item['pattern']['any_of'].append('q -[advmod|xcomp]-> a; q -[aux]-> t; t < q; q << a')
  item['roles'].update(q='<VERB, VerbForm=Part>',t='<AUX, lemma=ter, Number=Plur>')
  item['examples']['matches']+=['Temos trabalhado juntos.', 'Eles têm estudado juntos.']
  item['examples']['near_misses']+=['Tenho trabalhado juntos.', 'Ele tem estudado juntos.', 'Temos trabalhado aqui.']
 if id in ('nossos-n','nossas-n'):
  item['pattern']=dict(any_of=[item['pattern'],'n -[det]-> d; n -[nummod]-> q; d < q; q < n'])
  item['roles'].update(q='<NUM>')
  ex=['Os nossos dois filhos chegaram.','Nossas duas filhas chegaram.']
  item['examples']['matches'].append(ex[id=='nossas-n'])
  item['examples']['near_misses']+=[ex[id!='nossas-n'],'Os nossos dois carros chegaram.' if id=='nossas-n' else 'Nossas duas propostas chegaram.']
 if id in ('esses-n','essas-n'):
  item['pattern']=dict(any_of=[item['pattern'],'n -[det]-> d; n -[nummod]-> c; d < c; c < n'])
  item['roles'].update(c='<NUM>')
  item['examples']['matches']+=['Essas duas meninas são irmãs.' if id=='essas-n' else 'Esses dois livros são meus.']
  item['examples']['near_misses']+=['Esses dois livros são meus.' if id=='essas-n' else 'Essas duas meninas são irmãs.']
 if id in ('sao-meus','sao-minhas','sao-seus','sao-suas'):
  fem=id.endswith('as')
  item['roles']['n']=item['roles']['n'].replace('<NOUN,','<NOUN|PRON,')
  subject='Essas' if fem else 'Esses'
  ending=id.split('-')[1]
  item['examples']['matches'].append(f'{subject} são {ending}.')
  item['examples']['near_misses'].append(f'{subject} eram {ending}.')
 if id=='melhor-adv':
  item['pattern']=dict(any_of=['v -[advmod|obj]-> m; v < m','v -[advmod]-> h; h -[advmod|amod]-> m; v < m; m < h'])
  item['roles'].update(h='<ADV, surface=aqui|ali|lá|agora|hoje|assim>')
  item['examples']['matches']+=['Ela dorme melhor aqui.', 'Eles trabalham melhor de manhã.', 'Elas ouvem melhor agora.']
  item['examples']['near_misses']+=['Acho o livro melhor.', 'Quero comprar o melhor aqui.', 'Eu me sinto melhor aqui.']
 if id=='tirar-de-origem':
  item['pattern']=dict(any_of=[item['pattern'],item['pattern'].replace('n -[nmod]-> l','v -[obl]-> l')])
  item['examples']['matches']+=['A mãe tirou o leite da geladeira.']
 if id=='estar-adj-pl':
  item['pattern']=dict(any_of=[item['pattern'],item['pattern'].replace('n -[case]', 'q -[case]').replace('n; a -[cop]', 'q; a -[cop]').replace('n << v','q << v')])
  item['roles'].update(q='<NUM, surface!=um|uma|zero>')
  item['examples']['matches']+=['E os dois estão mobiliados?', 'Esses da caixa aqui estão bem maduros.']
  item['examples']['near_misses']+=['O outro está mobiliado.', 'Aquele está bem maduro.']
  item['examples']['matches']+=['Os quartos estavam limpos.', 'As camas estavam sujas.']
  item['examples']['near_misses'].append('As quadras eram novas.')
 if id=='com-ou-sem':
  item['pattern']=dict(any_of=[item['pattern'],item['pattern'].replace('p -[conj]-> n','n -[case]-> p')])
  item['examples']['matches'].extend(['Com ou sem leite?','É com ou sem gelo?'])
 if id=='onde-e-que':
  base=item['pattern']
  item['pattern']=dict(any_of=[part+'; '+edge for part in [base,base.replace('e -[fixed]-> c','v -[mark]-> c')] for edge in ['v -[obl|advmod]-> q','q -[csubj]-> v']])
  item['examples']['matches']+=['Onde é que eu pago?','Onde é que fica o banco?','Onde é que a gente paga?']
  item['examples']['near_misses']+=['Onde é a festa que você organiza?', 'O que é que você quer?']
 if id=='onde-foi-que':
  base=item['pattern']
  item['pattern']=dict(any_of=[base+'; v -[obl]-> q',base+'; q -[csubj]-> v',base+'; e -[ccomp]-> v',base.replace('q -[cop]-> e','v -[discourse]-> e; q -[csubj]-> v'),base.replace('q -[cop]-> e','e -[nsubj]-> q; e -[ccomp]-> v')])
  item['examples']['matches']+=['Onde foi que você viu a carteira?', 'Onde foi que ela deixou o casaco?', 'Onde foi que eu entrei?']
  item['examples']['near_misses']+=['Onde foi a festa que ela organizou?', 'Quando foi que eu entrei?']
 if id=='que-objeto':item['examples']['matches']+=['O dia que eu escolhi foi sexta-feira.','O curso que ela faz dura um ano.']
 if id=='com-quem':
  item['pattern']=dict(any_of=[item['pattern'],'v -[obj]-> q; v -[mark]-> p; v -[nsubj]-> s; p < q; q << s; s < v'])
 if id in ('alergia-a','misturar-com'):
  item['pattern']=dict(any_of=[item['pattern'],item['pattern'].replace('n -[nmod]-> f','v -[obl]-> f')])
 if id=='alergia-a':
  item['pattern']['any_of'].append(item['pattern']['any_of'][0].replace('n -[nmod]-> f','n -[obj]-> f'))
  item['examples']['matches'].append('Minha irmã tem alergia a peixe.')
  item['examples']['near_misses'].append('Eu tenho uma pergunta a fazer.')
 if id=='sub-ar':
  if 'c' in roles:
   item['pattern']=dict(any_of=['c -[mark]-> k; k << c','c -[advmod]-> d; d << c'])
   item['roles'].update(k='que',d='talvez')
  else:
   item['pattern']=dict(any_of=[item['pattern'],'v -[advmod]-> d; d << v; v -[nsubj]-> s; d << s; s << v; s.Number == v.Number','v -[advmod]-> d; d < v; ! v -[nsubj]-> _'])
   item['roles'].update(d='talvez')
  item['examples']['matches']+=['Espero que ela volte.','Talvez ele volte hoje.']
  item['examples']['near_misses']+=['Por favor, fale com a Ana.','Não fale com ele.','Agora fale com ela.']
 if id=='ordem-ar':
  item['pattern']+='; ! v -[advmod]-> talvez'
  item['examples']['near_misses']+=['Talvez fale com ela.','Espero que ela volte.']
 if id=='que-tal-inf':
  item['pattern']=dict(any_of=[item['pattern'],'v -[mark|advmod]-> q; v -[nsubj|advmod]-> t; q < t; t < v'])
 if id=='dar-para-alguem':
  item['pattern']=dict(any_of=[item['pattern'],'v -[obj]-> n; v -[obl|iobj|obj]-> r; r -[case]-> p; v << n; n < p; p << r'])
 if id=='preco-por':
  item['pattern']=dict(any_of=[item['pattern'],'v -[obj]-> n; n -[nmod]-> r; r -[case]-> p; r -[nummod]-> q; v << n; n < p; p < q; q < r'])
  item['roles']['n']='<NOUN>'
 if id in ('todo-dia-inteiro','todos-os','todas-as'):
  item['pattern']=dict(any_of=[item['pattern'],'n -[det]-> t; t -[fixed]-> d; t < d; d < n'])
 if id in ('todos-os','todas-as'):
  fem=id=='todas-as'
  item['roles']['q']='<NUM, surface!=um|uma|zero|'+('dois' if fem else 'duas')+'>'
  item['pattern']['any_of']+=[pat.replace('t < d; d < n','n -[nummod]-> q; t < d; d < q; q < n') for pat in item['pattern']['any_of']]
  item['examples']['matches']+=(['Todas as doze vagas estão abertas.','Todas as três salas estão abertas.'] if fem else ['Todos os seis alunos passaram.','Todos os cinco grupos receberam o convite.'])
  item['examples']['near_misses']+=(['Todas as dois portas estão abertas.','Todas as três livros chegaram.','Todas as três chegaram.'] if fem else ['Todos os duas meninos chegaram.','Todos os quatro meninas chegaram.','Todos os três chegaram.'])
 if id=='outras-n':
  item['text']='outras <nome ou número>'
  item['sense']='usar outras ao indicar elementos diferentes de um grupo feminino antes de um nome ou número'
  item['roles'].update(q='<NUM, surface!=um|uma|zero|dois>')
  item['pattern']=dict(any_of=[item['pattern'],'q -[det]-> d; d < q','n -[det]-> d; n -[nummod]-> q; d < q; q < n'])
  item['examples']['matches']+=['As outras cinco ainda não responderam.','E as outras duas?','As outras três máquinas continuavam funcionando.']
  item['examples']['near_misses']+=['As outras dois chegaram.','Outras três livros chegaram.','As outras já estão aqui.']
 if id=='elas-prep':
  item['roles']['c']=item['roles']['c'].replace('com|para','com|pra|para')
  item['examples']['matches']+=['Você pode responder pra elas?','Vou ligar pra elas.']
  item['examples']['near_misses']+=['Elas vão responder pra você.','Você pode responder pra eles?']
 if id=='em-frente-a':
  item['pattern']=dict(any_of=[item['pattern'],'v -[obl]-> h; v -[obl]-> n; h -[case]-> e; n -[case]-> p; e < h; h < p; p << n'])
  item['roles']['v']='<VERB, lemma=ficar|estar|morar|parar>'
 if id=='mais-grupo':
  item['pattern']=dict(any_of=[item['pattern'],'a -[det]-> d; a -[advmod]-> m; d -[cop]-> c; c < d; d < m; m < a','d -[cop]-> c; d -[amod]-> a; a -[advmod]-> m; c < d; d < m; m < a'])
 if id in ('igual-a','diferente-de'):
  item['pattern']=dict(any_of=[item['pattern'],'a -[obl]-> p; p -[nmod|advmod]-> n; n -[case]-> d; a < p; p < d; d << n'])
  item['roles']['d']='<ADP, surface=de|do|da|dos|das>'
 if id=='preferir-a':
  item['pattern']=dict(any_of=[item['pattern'],'v -[obj|xcomp]-> n; n -[nmod|obl]-> m; m -[case]-> p; v << n; n < p; p << m'])
 if id=='distancia-a':
  item['pattern']=dict(any_of=[item['pattern'],'n -[case]-> p; n -[det]-> u; p < u; u < n'])
  item['roles']['u']='<DET, surface=um>'
  item['examples']['near_misses'].append('Paradas a cada quilômetro.')
 if id=='em-atividade':
  item['pattern']=dict(any_of=[item['pattern'],
    'a -[obl]-> n; n -[case]-> p; p < n; ! n -[det]-> _; ! n -[nmod]-> _',
    'a -[obj]-> o; o -[nmod]-> n; n -[case]-> p; a << o; o < p; p < n; ! n -[det]-> _; ! n -[nmod]-> _'])
  item['roles'].update(a='<VERB, lemma!=entrar|chegar|estar>',n='<NOUN, Number=Sing, lemma=casa>',o='<NOUN>')
  item['examples']['matches']+=['Eu leio em casa.', 'Eu deixei a carteira em casa.', 'Em casa eu leio à noite.']
  item['examples']['near_misses']+=['Ela está em casa.', 'Ele estuda em uma casa.', 'Ela cozinha na casa da Ana.', 'Ela lê um livro em inglês.']
 if id=='de-meio':item['pattern']=dict(any_of=[item['pattern'],'n -[cop]-> v; n -[case]-> p; v << p; p < n'])
 if id in ('fui-ir','foi-ir','fomos-ir','foram-ir'):
  item['roles']['n']='<NOUN, lemma!=manhã|tarde|noite|madrugada|hora|ar|fim|meio-dia|meia-noite>'
  item['pattern']=dict(any_of=[item['pattern'],'n -[cop]-> v; n -[case]-> p; v < p; p < n'])
 if id in ('antes-inf','depois-inf'):
  item['pattern']=dict(any_of=[item['pattern'],'i -[mark]-> a; i -[mark]-> p; a < p; p < i'])
 if id=='faz-duracao':
  item['pattern']=dict(any_of=[item['pattern'],'v -[obj]-> n; n -[nummod]-> q; n -[acl:relcl]-> a; a -[obj/nsubj/mark]-> k; v < q; q < n; n < k; k << a'.replace('/','|')])
 if id=='quando-passado':
  item['pattern']=dict(any_of=[item['pattern'],'v -[advmod]-> q; q -[fixed]-> z; q < z; z << v'])
 if id in ('perfeito-ar1p','perfeito-er1p','perfeito-ir1p'):
  item['pattern']=dict(any_of=[item['pattern'],'v -[obj]-> ob; ob -[advmod]-> t'])
  item['roles']['ob']='<NOUN>'
 if id=='vez-por':
  p0=item['pattern']
  item['pattern']=dict(any_of=[p0,p0.replace('v -[obl]-> f','n -[nmod]-> f'),p0.replace('v -[obl]-> n','f -[nmod]-> n'),p0.replace('v -[obl]-> f; f -[det|nummod]-> q','v -[obl]-> q; q -[fixed]-> f')])
  item['examples']['matches']+=['Eu estudo uma vez por semana.','Eu vou à feira duas vezes por semana.','Eu leio uma vez por dia.']
  item['examples']['near_misses']+=['Eu vou à feira uma vez.','Eu estudo duas vezes na semana.']
 if id=='dar-acesso-para':
  item['examples']['matches'].append('A saída de emergência dá para a rua.')
  item['examples']['near_misses'].append('A moça da porta dá para o cliente um recibo.')
 if id=='parecido-com':item['examples']['matches'].append('Essa entrada é parecida com a do túnel.')
 if id=='nem-inf':item['pattern']=dict(any_of=[item['pattern'],item['pattern'].replace('i -[advmod]-> a','v -[advmod]-> a')])
 if id=='por-cima-de':
  item['roles']['v']='<VERB, lemma=passar|pular|andar|seguir|ir|voar>'
  item['pattern']=dict(any_of=[item['pattern'],item['pattern'].replace('h -[obl|nmod]-> n','v -[obl|advmod]-> h; v -[obl]-> n; v < t')])
 if not p:forms[t]=id;allforms[id]=[t]
 skills.setdefault(n,dict(op='upsert_skill',name=n,skill_type=typ,concepts=[]))['concepts'].append(item)
 ids[id]=t
ops+=list(skills.values())
if __name__=='__main__':
 slot=os.environ.get('LIB_RUN','done')
 prior=read(slot) if (S/slot).exists() else []
 def ident(o):return (o['op'],o.get('id',o.get('name')))
 latest={ident(o):o for o in prior}
 active=[o for o in ops if o!=latest.get(ident(o))]
 for i in range(0,len(active),50):
  batch=active[i:i+50]
  d=m('inspect_library',language=L)
  out=m('apply_library_concepts',language=L,expected_revision=d['revision'],operations=batch)
  print(str(out)[:1700],flush=True)
  if not out['ok']:save(slot+'err',out);sys.exit(1)
  prior+=batch;save(slot,prior)

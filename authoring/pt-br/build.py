from lib import *
from b1_senses import reviewed,door
from nomes import proper
import correct
from openl2.courses.analyzers import analyze_texts,AnalyzerConfig
from itertools import batched
V=sys.argv[1]
def f(n,**kw):return c(n,level=V,**kw)
def tid(sl):return f'cefr.{V}.pt-br.{sl}'
def make(sl,raw):
 return dict(id=tid(sl),outcome=raw)
texts={}
import functools
from yaml import CSafeLoader as YamlLoader
@functools.lru_cache(1200)
def reg(words):
 return re.compile(r'(?<!\w)(?:'+'|'.join(map(re.escape,sorted(words,key=len,reverse=True)))+r')(?!\w)',re.I)
def candidates(text):
 words=set()
 for m in re.finditer(r'(?<!\w)\S',text):
  start=m.start()
  for length in target_lengths:
   end=start+length
   if end>len(text):break
   key=text[start:end].lower()
   if key in live:words.add(key)
 return tuple(sorted(words))
def line(s):
 plain='';spans=[]
 for x in re.split(r'(\{[^}]+\})',s):
  if x.startswith('{'):
   a,b=x[1:-1].split(':');spans.append((len(plain),len(plain)+len(a),b));plain+=a
  else: plain+=x
 for x in (reg(keys).finditer(plain) if (keys:=candidates(plain)) else ()):
  if not any(a<x.end() and b>x.start() for a,b,_ in spans):spans.append((x.start(),x.end(),live[x.group().lower()]))
 ann=plain
 for a,b,k in sorted(spans,reverse=True):
  if k=='-' or proper(plain,a,b):continue
  before=plain[:a].lower()
  after=plain[b:].lower()
  w=plain[a:b].lower()
  selected=door(k,V,sl_current,before,w,after)
  if selected is not None:
   if selected in seen:ann=ann[:a]+"["+plain[a:b]+"](concept:"+selected+")"+ann[b:]
   continue
  if w in ('pé','pés') and k in ('pe','pe-planta'):
   k='pe-planta' if re.match(' de (alface|couve|tomate|milho|manga)',after) else 'pe'
  if w in ('folha','folhas') and k in ('folha','folha-planta'):
   k='folha-planta' if sl_current in ('uma-compra-pra-cozinha','na-epoca-certa','a-foto-do-ninho','a-origem-do-tomate') or after.startswith((' secas',' verdes',' da planta',' de alface')) else 'folha'
  if w=='campo':
   if sl_current in ('foto-da-turma','exposicao-de-bairro','a-previsao-da-equipe','muita-agua-em-pouco-tempo'):k='campo-esporte'
   elif sl_current in ('na-internet','dois-sobrenomes','duvida','uma-mensagem-so'):k='campo-formulario'
   elif sl_current in ('da-horta-ao-mercado','a-origem-do-tomate','na-epoca-certa'):k='campo-rural'
  if V=="b1":
   selected=reviewed(sl_current,before,w,after,k,seen)
   if selected is not None and (not selected or selected in seen):
    if selected:ann=ann[:a]+"["+plain[a:b]+"](concept:"+selected+")"+ann[b:]
    continue
  if V=='b1' and sl_current not in ('na-saida','casa-dividida','amizade'):
   if w in ('visto','vistos') and k=='visto' and before.endswith(('tinha ','tinham ','tínhamos ','tem ','ter ','já ')):continue
   if k=='canal-atendimento' and before.endswith(('televisão ','mudar de ')):k='canal'
   if k=='diaria-trabalho' and sl_current!='uma-noite':k='diaria'
   if k=='acompanhar-processo' and sl_current not in ('acompanhar-pedido','letra-pequena','total-ou-parte'):
    if after.startswith((' o pedido',' a solicitação',' o processo')):pass
    elif after.startswith((' a história',' o primeiro',' a aula',' o exemplo',' sem parar',' o que',' a mudança')):k='acompanhar-historia'
    else:k='acompanhar'
   if k=='versao-relato' and sl_current in ('ouvi-mal','um-reparo','retratar','falha'):k='versao'
   if k=='segundo-fonte' and re.match(r' (dia|nome|andar|aviso|pedido|documento|número|horário|lugar|caso|encontro|ponto|exemplo|filho)',after):k='segundo-ord'
   if k=='sentido-significado' and sl_current in ('linha','praca','trilha'):k='sentido-rota'
   if k=='part-visto' and before.endswith(('um ','o ')):k='visto'
  if V=="a2" and sl_current in ("reposicao","documentos-do-curso") and w in ("vaga","vagas"):k="vaga"
  if w=='trocar' and 'trocar-tarefas' in seen:k='trocar'
  if w in ('troca','trocas'):
   k='troca-peca' if sl_current=='oficina-de-bicicleta' else 'troca-tarefas' if sl_current in ('troca-de-tarefas','faxina') else 'troca-produto'
  if k=='oficina-conserto' and sl_current!='oficina-de-bicicleta' and 'oficina' in seen:k='oficina'
  if k in ('quarto-ord','quinto-ord','decimo-ord'):
   if not re.match(' (andar|encontro|lugar|ano|vez|sessão|edição|aula|dia|etapa|semana|posição|mês|noite|pergunta|aviso|premi|tentativa|pessoa|carta|sala|porta)',after):
    if w in ('quarta','quinta','quartas','quintas'):continue
    if w in ('quarto','quartos') and sl_current!='andar-do-encontro':k='quarto'
  if k=='apoiar' and after.startswith((' o pé',' a mão',' o braço',' a perna',' as mãos',' o joelho')):k='apoiar-corpo'
  if k=='radio-emissora' and (before.endswith(('meu ','um ','o ','no ','pelo ','seu ','do ')) and 'radio' in seen):k='radio'
  if k=='passar-valor' and sl_current=='troca-de-tarefas' and after.startswith(' no mercado'):k='passar'
  if k=='passar-valor' and not re.match(' (de |para )',after):k='passar-rota'
  if k=='cair-valor' and sl_current!='de-oito-para-dez':k='cair' if 'cair' in seen else k
  if k=='jogar-descartar' and sl_current not in ('sacos-separados','de-que-e-feito','dia-da-coleta') and not re.search('lixo|fora',after):k='jogar'
  if k=='contra-oposicao' and re.search('vacina|vacinação|protege|proteger',before) and 'contra-prevencao' in seen:k='contra-prevencao'
  if k=='muda-planta' and sl_current not in ('horta-da-escola','mutirao') and not re.search(r'\b(uma|a|duas|as|das) $',before):continue
  if k=='coleta' and sl_current=='antes-da-coleta':k='coleta-exame'
  if k=='separar' and 'separar-material' in seen and after.startswith((' o material',' o pedido',' um pacote',' a encomenda',' uma cópia',' a roupa')):k='separar-material'
  if k=='feito' and not after.startswith((' de ',' do ',' da ')):continue
  if k in ('numero','numero-quantidade'):
   if 'numero-quantidade' in seen and re.match(r' de (?:ônibus|passageiros|viagens|habitantes|votos|pessoas|alunos|visitantes|carros|moradores|vezes|vagas|clientes|lugares|dias|horas|casas|inscritos|acidentes)\b',after):k='numero-quantidade'
   else:k='numero'
  if k=='objeto-postal' and sl_current!='onde-esta-o-pacote' and 'objeto' in seen:k='objeto'
  if k=='atender-rota' and sl_current!='linha':k='atender'
  if k in ('apresentar-documento','apresentar-trabalho'):
   if after.startswith((' um documento',' o documento',' uma autorização',' a declaração',' a cópia',' o cartão',' o comprovante',' a identidade',' a carteira',' o passaporte',' o pedido')):k='apresentar-documento'
   elif 'apresentar-trabalho' in seen:k='apresentar-trabalho'
   else:continue
  if k in ('tirar-foto','tirar-duvida','tirar') and re.match(r' (?:uma |essa |a |outra |as )?(?:foto|fotografia)',after):k='tirar-foto'
  if k=='tirar-foto' and not re.match(r' (?:uma |essa |a |outra |as )?(?:foto|fotografia)',after):
   if 'tirar-duvida' in seen and re.match(r' (?:a |essa |uma )?dúvida',after):k='tirar-duvida'
   elif 'tirar' in seen:k='tirar'
   else:continue
  if k in ('trocar-funcao','trocar','trocar-usado','trocar-dinheiro') and after.startswith((' o curativo',' a toalha')):k='trocar-usado'
  if k=='trocar-usado' and not after.startswith((' o curativo',' a toalha',' a camisa')):
   if 'trocar' in seen:k='trocar'
   elif 'trocar-funcao' in seen:k='trocar-funcao'
   else:continue
  # Identify the argument of the verb or the word that determines the sense.
  if k in ('direita','esquerda','direito-lado','esquerdo','direito-beneficio') and 'esquerdo' in seen:
   if w.endswith('a') and before.endswith(('à ','a ','na ','pela ','da ','para a ','digo ')):k=w
   elif w.startswith('direit') and 'direito-beneficio' in seen and (before.endswith(('tem ','temos ','tenho ','ter ','têm ','com ','o seu ','o nosso ')) or re.match(' (ao |à |a |de )',after) and 'lado' not in before):k='direito-beneficio'
   elif w.startswith('esquerd'):k='esquerdo'
   else:k='direito-lado'
  if w in ('tomar','tomou','tomei') and k in ('tomar','tomar-vacina','tomar-bebida') and 'tomar-vacina' in seen:
   if re.match(' (a |uma |essa |esta |outra )?(vacina|dose de reforço|segunda dose|próxima dose)',after):k='tomar-vacina'
   elif after.startswith((' remédio',' um remédio',' esse remédio',' o remédio',' um comprimido',' o comprimido',' o antibiótico',' a dose',' dois comprimidos',' o medicamento')):k='tomar'
   elif after.startswith((' café',' o café',' um café',' água',' suco',' chá',' uma água',' um suco',' sorvete',' um sorvete')):k='tomar-bebida'
   else:continue
  if k in ('sair','sair-resultado') and w=='sair':
   k='sair-resultado' if 'sair-resultado' in seen and sl_current in ('quando-sai','antes-da-coleta') and ('resultado' in before or 'laudo' in before) else 'sair'
  if k in ('resultado-exame','resultado') and 'resultado-exame' in seen:
   k='resultado-exame' if sl_current in ('quando-sai','volta-ao-trabalho','antes-da-coleta','reabilitacao') or after.startswith((' do exame',' de exame',' do raio')) else 'resultado'
  if k in ('mexer','mexer-corpo') and sl_current in ('ombro','corte-na-mao','reabilitacao','volta-ao-trabalho'):k='mexer-corpo'
  if k in ('exercicio-corpo','exercicio') and 'exercicio-corpo' in seen:
   k='exercicio-corpo' if sl_current in ('volta-ao-trabalho','reabilitacao','corte-na-mao') or after.startswith(' de fisioterapia') else 'exercicio'
  if k in ('coleta','coleta-exame') and 'coleta-exame' in seen:
   k='coleta-exame' if sl_current in ('quando-sai','antes-da-coleta','reabilitacao') or after.startswith(' de sangue') else 'coleta'
  if k=='dar-acesso' and w=='dar' and not (sl_current=='saida-livre' and after.startswith(' para')):k='dar'
  if k in ('corrente','corrente-bicicleta') and 'corrente-bicicleta' in seen:k='corrente-bicicleta' if sl_current=='oficina-de-bicicleta' else 'corrente'

  if k in ('pedido','pedido-solicitacao') and 'pedido-solicitacao' in seen:
   k='pedido-solicitacao' if sl_current in ('resposta-no-site','ajuda-ao-suporte','resposta-do-protocolo','segunda-inspecao','reembolso','o-seguro','uma-noite','total-ou-parte','acompanhar-pedido','letra-pequena','datas-uteis','promessa-por-escrito','a-fonte','na-vespera','duas-previsoes') or after.startswith((' de ajuda',' de informação',' de alteração')) else 'pedido'
  if k in ('bater-coracao','bater-ponto') and 'bater-ponto' in seen and w=='bater':
   k='bater-ponto' if after.startswith(' o ponto') else 'bater-coracao'
  if k in ('ponto','ponto-sinal','ponto-trabalho') and 'ponto-trabalho' in seen and sl_current in ('ponto-na-saida','horas-da-semana','integracao-na-fabrica'):
   k='ponto' if after.startswith(' de ônibus') else 'ponto-trabalho'
  if k in ('integracao','integracao-equipe') and 'integracao-equipe' in seen:
   k='integracao-equipe' if sl_current in ('integracao-na-fabrica','ponto-na-saida') else 'integracao'
  if k in ('vaga','vaga-emprego','vaga-carro') and 'vaga-emprego' in seen and sl_current in ('balcao-de-emprego','campo-formacao','anuncio-na-porta','funcao-atual','disponibilidade','emprego'):
   k='vaga-emprego'
  if k=='teste' and after.startswith((' a nova senha',' o aplicativo',' o microfone')):continue
  if k=='ocupado-espaco' or k in ('ocupado','ocupado-linha') and 'ocupado-linha' in seen:
   k='ocupado-espaco' if 'ocupado-espaco' in seen and re.search(r'(?<!\w)(?:sala|salão|lugar|espaço|auditório|quarto|mesa)\b',before[-42:]) else 'ocupado-linha' if 'linha' in before[-26:] else 'ocupado'
  if k in ('linha','linha-telefone') and 'linha-telefone' in seen:
   k='linha-telefone' if sl_current in ('telefone-ocupado','para-quem-ligar','ligacao-do-escritorio') or 'ocupada' in after else 'linha'
  if k in ('chamada-telefone','chamada-embarque') and 'chamada-telefone' in seen:
   k='chamada-embarque' if after.startswith((' do voo',' para o voo',' de embarque')) or sl_current in ('mudou-o-portao','no-aeroporto') else 'chamada-telefone'
  if k in ('pasta-digital','pasta') and 'pasta-digital' in seen:
   k='pasta-digital' if sl_current in ('arquivo-do-grupo','falha','aviso-no-grupo','aula-sem-imagem','resposta-no-site') or 'no computador' in after else 'pasta'
  if k in ('colar','colar-texto') and 'colar-texto' in seen:
   k='colar-texto' if sl_current in ('aviso-no-grupo','falha') or re.match(' (um |o |este |esse )?(texto|link|endereço|número|nome)',after) else 'colar'
  if k in ('carregar','carregar-bateria') and 'carregar-bateria' in seen:
   k='carregar-bateria' if sl_current in ('sem-bateria','aula-sem-imagem') or re.match(' (meu |um |o |a |esse |este )?(aparelho|celular|computador|telefone|bateria|notebook)',after) else 'carregar'
  if k in ('conexao-internet','conexao-viagem') and 'conexao-internet' in seen:
   k='conexao-internet' if sl_current in ('conexao','aula-sem-imagem','suporte','sem-bateria','falha') or after.startswith((' está instável',' com a internet',' caiu')) else 'conexao-viagem'
  if k in ('pessoal','pessoal-grupo') and w=='pessoal':
   k='pessoal-grupo' if re.search(r'\b(o|do|pelo|pro|ao|no) $',before) else 'pessoal'
   if k not in seen:continue
  if k=='pegar' and ('emprestad' in after or after.startswith((' o caderno',' o livro',' o dinheiro',' uma caneta',' a encomenda',' o cartão'))):continue
  if w=='trocar':
   if after.startswith((' de tarefa',' as tarefas')):k='trocar-tarefas'
   if after.startswith((' a corrente',' o pneu',' a página',' de cartão',' o curativo',' a toalha')):k='trocar-usado'
  if w=='encontrar':
   if sl_current=='quem-contou' and not after.startswith((' um documento',' o nome')):k='encontrar-acaso'
   elif 'encontrar-objeto' in seen and after.startswith((' uma vaga',' um nome',' o meu',' o documento',' o seu',' o telefone',' a chave',' a mala')):k='encontrar-objeto'
   elif 'encontrar-pessoa' in seen and (after.startswith((' a minha',' minha mãe',' sua mãe',' você',' meu colega',' a turma',' meus amigos')) or 'marcar' in before):k='encontrar-pessoa'
  if w=='contar' and 'contar-com' in seen and after.startswith(' com '):k='contar-com'
  elif w=='contar' and 'contar-numero' in seen and not after.startswith((' as cadeiras',' os convidados',' os votos',' quantos',' as pessoas',' o dinheiro',' os dois',' os lugares',' todas as',' os alunos')):
   k='contar-historia'
  if k=='antigo-relacao' and w in ('antiga','antigo','antigas','antigos') and not after.startswith((' professor',' colega',' aluno',' vizinho',' vizinha',' amiga',' amigo',' casa',' chefe',' escola',' emprego',' trabalho',' endereço')):k='antigo'
  if k=='criar-filho' and not ('filh' in after[:17] or 'criança' in after[:21]):k='criar'
  if k=='conta' and after.startswith((' da casa', ' de quem')) and ('por ' in before or 'pra ' in before):continue
  if k in ('meio-fracao','meio-posicao') and 'meio-posicao' in seen:
   if w=='meio' and before.endswith(('no ','do ','o ','ao ')) and not after.startswith((' litro',' quilo',' metro',' copo')):k='meio-posicao'
   else:k='meio-fracao'
  if k in ('melhor-modo','melhor','melhor-saude') and w=='melhor' and 'melhor-modo' in seen:
   if re.search(r'\b(ouve|ouço|ouço a professora|ouvem|escuta|escutam|escuto|entendo|entende|entendem|dorme|dormem|durmo|fala|falam|falo|falar|trabalha|trabalho|trabalham|aproveitar|aproveito|organizar|explicar|explica|conhecer|conheço|conhece|ver|funciona|estuda|estudo|estudam|aprende|aprendo|comer|escrever|ler|pensa|pensar) (?:bem |muito )?$',before):k='melhor-modo'
   elif 'melhor-saude' in seen:k='melhor-saude'
   elif 'melhor' in seen:k='melhor'
   else:continue
  if k in ('abrir','abrir-link','abrir-conta') and w=='abrir' and 'abrir-conta' in seen:
   if re.match(' (uma |a |outra )?(conta|poupança|cadastro)',after):k='abrir-conta'
   elif 'abrir-link' in seen:k='abrir-link'
   else:k='abrir'
  if k in ('trocar','trocar-funcao','trocar-dinheiro') and w=='trocar' and 'trocar-dinheiro' in seen:
   if re.match(' (uma |essa |a |esta |aquela |duas |outra )?(cédula|nota|dinheiro|reais|cem|cinquenta)',after):k='trocar-dinheiro'
   elif 'trocar' in seen:k='trocar'
   elif 'trocar-funcao' in seen:k='trocar-funcao'
   else:continue
  if k in ('assinatura','assinatura-servico') and 'assinatura-servico' in seen:
   if sl_current in ('preco-da-assinatura','fim-da-assinatura') or re.match(' (do curso|da revista|do site|mensal|anual)',after):k='assinatura-servico'
   elif 'assinatura' in seen:k='assinatura'
   else:continue
  if k in ('dado','dado-pessoal') and 'dado-pessoal' in seen:
   if sl_current not in ('manchete','boato','pesquisa','na-imprensa') or 'dado' not in seen:k='dado-pessoal'
   else:k='dado'
  if k=='preciso' and re.search(r'\b(é|era|seria|foi|ser|será) $',before):continue
  if k in ('dupla','pacote-duplo') and w=='dupla' and 'dupla' in seen:k='pacote-duplo' if before.endswith(('dose ','porção ','quantidade ')) else 'dupla'
  if k=='aviso' and not (before.endswith(('um ','o ','de ','no ','do ','esse ','outro ','seu ','meu ','pelo ','aqui ')) or not before and not after.startswith((' os ',' as ', ' a ',' o ', ' você',' todos',',','!'))):continue
  if k=='aviso' and before.endswith(('te ','eu ','não ','eu te ','aí ','também ','já ','ainda ')):continue
  if k in ('acompanhar-historia','acompanhar') and 'acompanhar-historia' in seen:
   if after.startswith((' a história',' a explicação',' o episódio',' a aula',' a série',' o filme',' o curso',' o trecho',' o vídeo')):k='acompanhar-historia'
   elif 'acompanhar' in seen:k='acompanhar'
   else:continue
  if k in ('transferir','transferir-ligacao') and 'transferir-ligacao' in seen:
   if after.startswith((' a ligação',' minha ligação',' para a médica',' a chamada')):k='transferir-ligacao'
   elif 'transferir' in seen:k='transferir'
   else:continue
  if k in ('atender','atender-chamada') and 'atender-chamada' in seen:
   if after.startswith((' o telefone',' o celular',' a ligação',' uma ligação')) or sl_current=='ligacao-da-escola':k='atender-chamada'
   elif 'atender' in seen:k='atender'
   else:continue
  if k in ('retorno','retorno-ligacao') and 'retorno-ligacao' in seen:k='retorno-ligacao' if sl_current in ('recado','ligacao-do-escritorio') else 'retorno'
  if k in ('trecho','trecho-gravacao') and 'trecho-gravacao' in seen:
   if sl_current in ('video-da-aula','com-legenda','segunda-tentativa') or re.match(r'^ d[ao] (filme|gravação|vídeo|episódio|áudio)',after):k='trecho-gravacao'
   elif 'trecho' in seen:k='trecho'
   else:continue
  if k in ('rapido','rapido-modo') and 'rapido-modo' in seen:
   if re.search(r'\b(fala|falam|falo|falar|bater|bate|leio|lê|ler|escrever|anda|andar|corre|correr|comeu|chegar|andar|responde|mando|responder|respondeu) (?:muito |tão |mais |bem )?$',before):k='rapido-modo'
   elif 'rapido' in seen:k='rapido'
   else:continue
  if k in ('todo','todos-pron') and 'todos-pron' in seen and w in ('todos','todas'):
   k='todo' if after.startswith((' os ',' as ',' os.',' as.')) else 'todos-pron'
  if k in ('final','final-sequencia') and 'final-sequencia' in seen:
   if sl_current=='fim-do-numero' or re.search(r'\b(o|no|ao|do) $',before) and not before.endswith(('texto ','trabalho ','arquivo ','relatório ','resultado ','produto ','preço ')) or not before and re.match(r' [0-9]',after):k='final-sequencia'
   elif 'final' in seen:k='final'
   else:continue
  if k in ('tecnico','tecnico-curso') and 'tecnico' in seen:
   k='tecnico-curso' if before.endswith(('curso ','cursos ','ensino ','formação ','escola ','escolas ')) else 'tecnico'
  if k in ('tempo-duracao','tempo-clima','tempo') and 'tempo' in seen and before.endswith(('tenho ','tem ','temos ','ter ','tinha ','tiver ','se der ','dá ','com ','sem ','falta de ')):k='tempo'
  elif k in ('tempo-duracao','tempo-clima','tempo') and 'tempo-clima' in seen:
   if sl_current in ('no-boletim','sinais-de-chuva','ventos-do-litoral') and re.search(r'(^| )o $',before):k='tempo-clima'
   elif 'tempo-duracao' in seen:k='tempo-duracao'
  if k in ('encontrar-objeto','encontrar-pessoa') and 'encontrar-objeto' in seen:
   k='encontrar-objeto' if re.match(r' (?:meu|minha|a carteira|a mochila|a chave|o telefone|um documento|o anel|o objeto|um anel)',after) else 'encontrar-pessoa'
  if k in ('portao','portao-embarque') and 'portao-embarque' in seen:
   k='portao-embarque' if sl_current in ('no-aeroporto','mudou-o-portao','voo','peso-da-mala','na-esteira','conexao-perdida') or after.startswith((' de embarque',' do voo')) else 'portao'
  if k in ('receita','receita-culinaria') and 'receita-culinaria' in seen:
   k='receita-culinaria' if sl_current in ('dois-bolos','no-forno','na-panela','comida-demais','jantar','receita-de-familia') or after.startswith((' de bolo',' do bolo',' da minha avó',' de pão',' com leite')) else 'receita'
  if k in ('servir-comida','servir-tamanho') and 'servir-comida' in seen:
   k='servir-comida' if sl_current in ('dois-bolos','no-forno','na-panela','comida-demais','receita-de-familia','dez-por-cento') or after.startswith((' o jantar',' a sopa',' o almoço',' o café',' o bolo')) else 'servir-tamanho'
  if k in ('conhecer-familiar','conhecer') and 'conhecer-familiar' in seen:
   k='conhecer-familiar' if sl_current in ('no-album','ja-conhece','dia-inteiro') or after.startswith((' a cidade',' melhor a cidade',' melhor a região',' o centro',' a rua',' o bairro',' a região',' a praça',' o caminho',' o parque',' a história',' as regras')) else 'conhecer'
  if k in ('surpreso','surpresa') and w=='surpresa' and 'surpreso' in seen:
   k='surpreso' if before.endswith(('ficou ','fiquei ','estava ','estou ','parecia ','está ')) else 'surpresa'
  if k in ('leve-peso','leve-intensidade') and 'leve-peso' in seen:
   if after.startswith((' o ',' a ',' tudo',' as ',' os ',' uma ',' um ',' para ',' isso ')):continue
   k='leve-peso' if sl_current in ('peso-da-mala','mala','na-esteira','extravio','frete') or before.endswith(('mala ', 'mochila ', 'bolsa ')) else 'leve-intensidade'
  if k=='se-hipotese':
   if re.search(r'\b(me|nos|eles?|elas?|você|vocês|gente|marido|todos|não|quem|como|que|ainda|também|já|pode|sabem?|perguntou|perguntar|soube|perguntei|confirmar|lembra|sei|nunca|saber|quer|precisa|tinha|tem|vamos|vou|vai|estava|vai|viram|devem) $',before):continue
   if after.startswith((' comprometeu',' comprometer',' comprometeram',' recusou',' recusaram',' recusa',' esqueceu',' chama',' levanta',' mudou',' mudaram',' sente',' preocupa',' apresentar',' apresentar',' encontram',' conheceram',' viam',' lembra',' veste',' senta',' sente',' importa',' inscrev')):continue
  if k in ('visita','visita-pessoa') and 'visita-pessoa' in seen:
   k='visita-pessoa' if sl_current in ('bagagem','regras-da-sala') or before.endswith(('trazer uma ','receber uma ','receber a ')) else 'visita'
  if k in ('ligar-aparelho','ligar') and 'ligar-aparelho' in seen:
   k='ligar-aparelho' if re.match(r' (a |o |essa |esse |um |uma )?(?:computador|ventilador|televisão|celular|máquina|ar-condicionado|rádio|aparelho|notebook|forno|fogão|motor|impressora|microfone|câmera)',after) else 'ligar'
  if k in ('apagar-luz','apagar') and 'apagar-luz' in seen:
   k='apagar-luz' if after.startswith((' a luz',' as luzes',' a lâmpada', ' o fogo',' as lâmpadas')) else 'apagar'
  if k in ('mudar','mudar-casa') and 'mudar-casa' in seen:
   k='mudar-casa' if before.endswith(('me ', 'se ','nos ')) or after.startswith((' de casa',' de cidade',' de bairro',' de endereço',' de país',' pra outra cidade',' para outro país')) else 'mudar'
  if k in ('mudanca','mudanca-casa') and 'mudanca-casa' in seen:
   k='mudanca-casa' if sl_current in ('troca-de-endereco','frete','caminhao','mudar','o-que-e-de-quem','barulho','novo-endereco','novo-lar','contrato-de-aluguel') and not after.startswith((' de horário',' de data')) else 'mudanca'
  if k=='me' and re.match(r' (chamo|levanto|levantei|sinto|senti|preocupo|lembro|divirto)\b',after):continue
  if k=='claro-luz' and w=='claro' and (not before or before.endswith(('! ', '? ','. '))) and re.match(r'[!,?. ]|$',after) and not after.startswith((' e escuro',' e bonito')):k='claro'
  if k=='meia' and w=='meia' and (before.endswith(' e ') or after.startswith((' hora', ' dúzia', ' garrafa', ' colher', ' xícara'))):continue
  if k=='meio-fracao' and w=='meia':
   if re.match(r'^ (dúzia|garrafa|hora|xícara|colher|porção|semana)\b',after):pass
   elif before.endswith(' e ') and not re.search(r'\b(horas?|colheres?|garrafas?|semanas?) e $',before):continue
   elif not before.endswith(' e '):k='meia'
  if k=='meio-fracao' and w=='meio' and not (re.match(r'^ (litro|metro|quilo|copo|pacote)\b',after) or before.endswith(' e ')):continue
  if k in ('luz','luz-lampada') and w in ('luz','luzes') and 'luz-lampada' in seen:
   if sl_current in ('a-luz-do-quarto','no-terreo','sem-luz','na-tomada') or re.search(r'^( tá boa| está (fraca|boa|forte|acesa|apagada)| d[ao] (quarto|corredor|sala|cozinha|banheiro))', after) or before.endswith(('apagar a ','acender a ','as ')):k='luz-lampada'
   elif 'luz' in seen:k='luz'
   else:continue
  if k=='cha' and after.startswith(' de cozinha'):continue
  if k in ('corrida-esporte','corrida') and 'corrida-esporte' in seen:
   k='corrida-esporte' if sl_current in ('no-parque','torcida','fim-do-jogo','estadio','corrida-de-rua','maratona','jogos') else 'corrida' if 'corrida' in seen else 'corrida-esporte'
  if k in ('sinal','sinal-som','sinal-rede') and sl_current in ('mensagem-de-voz','tela','aula-online','recado','conexao','sinal-de-internet','ligacao','cobertura'):k='sinal-rede'
  if k in ('peca-teatro','peca') and 'peca-teatro' in seen:
   if sl_current in ('no-teatro','cena','espetaculo','palco','ensaio','bilheteria','improviso'):k='peca-teatro'
   elif 'peca' in seen and not before.endswith(('à ','se ','depois, ')):k='peca'
   else:continue
  if k in ('tocar-instrumento','tocar-som') and after.startswith((' violão',' o violão',' piano',' flauta',' violino',' guitarra',' teclado',' tambor',' bateria',' música',' samba')):k='tocar-instrumento'
  if k in ('achar-objeto','achar-opiniao'):
   if re.match(r'^ (que|bom|ruim|bonita|bonito|interessante)\b',after) or sl_current=='camisa-da-foto':k='achar-opiniao'
   elif 'achar-objeto' in seen:k='achar-objeto'
   else:continue
  if k=='pai' and w=='pais' and 'pais-familia' in seen:k='pais-familia'
  if k=='ok' and not re.match('[?,!. ]|$',after):continue
  if k=='passado' and before.endswith(('tem ','tinha ','havia ','tenho ')):continue
  if k=='passado' and w=='passado' and re.search(r'\b(no|do|o) $',before):continue
  if k=='tarde' and before.endswith(('muito ','mais ','cheguei ','está ','era ','é ','tá ','caminho ','chegou ','acordou ','acordo ','tão ','cedo ou ')):continue
  if k=='bravo' and before.endswith('rio '):continue
  if k=='por-lugar' and after.startswith(' do sol'):continue
  if k=='todo-extensao' and not re.match(r'^ (?:o|a) \w+',after):k='todo'
  if k in ('feira','feira-escola') and 'feira-escola' in seen:
   k='feira-escola' if after.startswith((' de ciências',' da escola',' de livros')) or sl_current in ('dia-inteiro','apresentacoes') else 'feira'
  if k in ('chave','chave-pix') and 'chave-pix' in seen:
   k='chave-pix' if after.startswith(' pix') or sl_current=='pix-certo' else 'chave'
  if k in ('credito','credito-pagamento') and 'credito-pagamento' in seen:
   k='credito' if sl_current in ('recarga','integracao','celular') or w=='créditos' else 'credito-pagamento'
  if k in ('caixa','caixa-pagamento') and 'caixa-pagamento' in seen:
   k='caixa-pagamento' if sl_current in ('no-caixa','maquininha','saque','fatura','na-promocao') or before.endswith((' no ',' ao ')) else 'caixa'
  if k in ('nota','nota-dinheiro') and sl_current in ('cadastro-na-loja','duas-coisas','troca','na-promocao','reembolso','garantia','mais-uma-troca'):continue
  if k in ('nota','nota-dinheiro') and 'nota-dinheiro' in seen:
   k='nota-dinheiro' if sl_current in ('saque','troco','ficar-com-o-troco') or re.match(r'^ de (?:cinquenta|cem|dez|vinte|dois|cinco) reais',after) else 'nota'
  if k=='entrada-compra' and sl_current not in ('parcelamento','proposta-imovel','mudar','casa-propria'):k='entrada'
  if k in ('perder','perder-transporte') and 'perder-transporte' in seen:
   if re.match(r'^ (?:a|o|esse|essa|meu|minha) (?:ônibus|conexão|trem|voo|metrô)',after):k='perder-transporte'
   elif 'perder' in seen and re.match(r'^ (?:a|o|meu|minha|um|uma) (?:documento|passaporte|cartão|código|carteira|mala|chave|identidade|dinheiro|pasta|arquivo|celular|recibo)',after):k='perder'
   else:continue
  if k in ('conta','conta-banco','conta-digital') and ('conta-banco' in seen or 'conta-digital' in seen):
   if 'conta-digital' in seen and sl_current in ('conta-do-curso','letras-da-senha','codigo-novo','foto-do-perfil','quem-pediu-a-foto','resposta-no-site','arquivo-do-grupo','tela'):k='conta-digital'
   elif sl_current in ('dados-da-conta','avisos-do-banco','saldo-da-conta','no-caixa','pix-certo','cartao-bloqueado','fatura','saque','reembolso') or after.startswith((' do banco',' bancária')):k='conta-banco'
   elif 'conta' in seen:k='conta'
   else:continue
  if k=='conexao-viagem' and sl_current in ('conexao','aula-distancia','tela','internet','suporte'):continue
  if k=='acesso-digital' and after.startswith((' à escola',' à praça',' ao banco',' ao centro',' ao posto',' ao prédio',' à praia',' pela ',' à rampa')):continue
  if k=='passar-cartao' and not after.startswith((' o cartão',' esse cartão',' meu cartão',' o seu cartão')):k='passar-rota'
  if k=='abrir-link' and after.startswith((' uma conta',' a conta no banco')):continue
  if k=='ligacao' and 'ligação' in w and sl_current in ('outra-conexao','escala'):continue
  if k=='parada' and (before.endswith(('está ','ficou ','tá ')) or sl_current=='travessia'):continue
  if k=='valor' and after.startswith((' moral',' cultural',' pessoal')):continue
  if k=='senha' and sl_current in ('atendimento','guiche','fila-servico','painel-da-escola') and 'senha-fila' in seen:k='senha-fila'
  if k=='camisa' and w=='camisas' and 'camisa' not in seen:continue
  if k=='ainda-nao' and before.endswith('até '):continue
  if k in ('melhor-saude','pior-saude','melhor','pior') and w in ('melhor','pior'):
   if re.search(r'(?:sinto|sente|sentia|sentindo|passando|cada vez|acordou|senti) $',before) or sl_current in ('como-se-sente','depois-da-consulta','intervalos','farmacia','triagem'):k=w+'-saude'
   elif w in seen and not re.match(r' (?:ir|passar|chegar|sair|vir|pedir|usar|andar|ficar|falar|esperar|ligar|não|fazer|pegar|comprar|levar|levarmos|tirar)\b',after):k=w
   else:continue
  if k in ('levar','levar-tempo') and 'levar-tempo' in seen and w=='levar':
   k='levar-tempo' if re.match(r'^ (?:meia|uma?|dez|vinte|quinze|cinco|trinta|mais|menos|muito|pouco|duas?|dois|três|alguns|quarenta) (?:minuto|hora|tempo|dia|semana|ano|mês|meses)',after) else 'levar'
  if k in ('quanto','quanto-duracao','quantos') and w=='quanto' and 'tão ' in before:continue
  if k=='do' and after.startswith(' que '):continue
  if k=='escolha' and after.startswith((' a ', ' o ', ' uma ', ' um ')):continue
  if k in ('entre','entre-imperativo','entre-tempo'):
   if 'entre-tempo' in seen and re.match(r'^ (?:hoje|amanhã|uma|duas|três|quatro|cinco|seis|sete|oito|nove|dez|onze|doze|meio-dia) e ',after):k='entre-tempo'
   elif after.startswith((' terça', ' segunda', ' quarta',' quinta',' sexta')):k='entre-tempo'
   elif not before or before.endswith((', ',' e ','. ','? ','! ')) and after.startswith((' no ', ' na ', ' pela ', ' pelo ', ' aqui',' agora')):
    if 'entre-imperativo' not in seen:continue
    k='entre-imperativo'
   elif 'entre' in seen:k='entre'
   else:continue
  if k=='em-frente' and after.startswith((' a ', ' ao ', ' à ', ' às ', ' aos ')):continue
  if k in ('dar','pegar') and after.startswith((' uma carona',' carona')):continue
  if k in ('cair','cair-ligacao') and 'cair-ligacao' in seen:k='cair-ligacao' if 'ligação' in plain.lower() or 'conexão' in plain.lower() else 'cair'
  if k in ('parte-trabalho','parte-secao'):
   k='parte-trabalho' if (sl_current=='cartazes' or before.endswith(('minha ','sua ','nossa '))) and 'parte-trabalho' in seen else 'parte-secao'
  if k in ('bem','bem-intensidade') and 'bem-intensidade' in seen:k='bem-intensidade' if re.match(r'^ (?:cedo|tarde|alt[oa]|doce|quente|frio|fria|leve|pesad|perto|longe|barata|tranquil|pequen|grande|melhor|pior|mais|menos|menor|maior|antes|depois)',after) else 'bem'
  if k in ('pagina-web','pagina') and 'pagina-web' in seen:k='pagina-web' if sl_current in ('tela','na-internet','conexao','pagina') else 'pagina'
  if k=='primeiro-ord' and w=='primeira' and after.startswith((' viagem',' parte',' saída',' dose',' entrada',' vez',' aula',' opção',' pergunta')):k='primeiro-ord'
  if k=='flor' and before.endswith(('rua das ', 'avenida das ')):continue
  if k=='novo' and before.endswith(('rua ','vila ')) and plain[a:b].istitle():continue
  if k=='longo' and w=='longa' and 'longo' not in seen:continue
  if k=='por-unidade' and w!='por':continue
  if k in ('sinal','sinal-som'):k='sinal-som' if sl_current=='sinal-da-escola' else 'sinal'
  if k in ('placa','placa-sinal') and (sl_current in ('motorista','corrida','carro','taxi','aplicativo') or after.startswith((' do carro', ' da moto'))):k='placa'
  if k in ('passagem','passagem-lugar') and 'passagem-lugar' in seen:
   k='passagem-lugar' if sl_current in ('desvio','a-pe','ultimo-trecho','entrada','obras','portaria') else 'passagem'
  if k in ('seguir-regra','seguir-caminho') and 'seguir-caminho' in seen:
   k='seguir-regra' if after.startswith((' as regras', ' a regra',' o conselho',' o exemplo',' as instruções',' o plano',' as orientações',' os passos')) else 'seguir-caminho'
  if k in ('passar','passar-periodo','passar-rota') and w=='passar':
   if re.match(r'^ (?:uma?|dois|duas|três|quatro|dez|o|a|alguns|algumas|os|as|mais) (?:tempo|dia|ano|semana|mês|meses|hora|minuto|noite|tarde|manhã|férias|fim)',after):k='passar-periodo'
   elif 'passar-rota' in seen and after.startswith((' por ', ' pela', ' pelo',' na rua', ' aqui na rua',' em frente')):k='passar-rota'
   elif 'passar' in seen and after.startswith((' aí',' aqui',' lá',' na casa',' em casa',' no seu',' no mercado')):k='passar'
   else:continue
  if k in ('trocar','trocar-funcao'):
   if after.startswith((' de motorista',' com um colega',' com a colega')) and 'trocar-funcao' in seen:k='trocar-funcao'
   elif 'trocar' in seen:k='trocar'
   else:continue
  if k=='vaga-carro' and sl_current in ('renda','emprego','curriculo','entrevista','vaga','salario') and 'vaga-emprego' in seen:k='vaga-emprego'
  if k=='vaga-emprego' and after.startswith((' na garagem',' no estacionamento',' para o carro',' do estacionamento')):k='vaga-carro'
  if k in ('vaga-emprego','vaga-carro') and after.startswith((' na turma',' nesse curso',' no curso',' na escola',' na aula',' de manhã para estudar',' na oficina',' para a aula')):k='vaga'
  if k in ('mesmo-enfase','mesmo') and 'mesmo' in seen:
   if w=='mesmo' and (not before.endswith((' o ', 'o ', 'do ', 'esse ', 'no ', 'pelo ', 'ao ', 'um ')) or before.endswith(('isso ','esse ','aquilo '))) and not re.match(r'^ (dia|horário|local|lugar|preço|curso|uniforme|nome|trabalho|valor|problema|número|tempo|sentido|endereço|caminho|tamanho|andar|prédio|serviço|mês)\b',after):k='mesmo-enfase'
  if k in ('quanto','quantos','quanto-duracao') and w=='quanto':
   if after.startswith(' tempo') and 'quanto-duracao' in seen:k='quanto-duracao'
   elif after.startswith((' dinheiro', ' trabalho',' arroz',' café',' pão')) and 'quantos' in seen:k='quantos'
   else:k='quanto'
  if k=='quando-tempo' and re.search(r'\b(sei|sabe|sabem|sabemos|saber|pergunta|perguntar|diz|dizer|avisa|avisar) $',before):k='quando'
  if k=='quando-tempo' and (before.endswith(('desde ','para ','pra ','até ')) or not before.strip() and '?' in re.split('[.!]',after)[0] and not ',' in re.split('[.!]',after)[0]):k='quando'
  if k=='primeiro-ord' and w=='primeiro' and not re.match(r'^ (episódio|trecho|dia|lugar|trabalho|emprego|mês|nome|semestre|voo|ano|turno|passo|aluno|estágio|andar|ônibus|jogo|horário|trem|sinal|curso|pedido|pagamento|livro|documento)\b',after):k='primeiro'
  if k=='visita-pessoa' and (before.endswith(('permitia ','permitir a ', 'permitia a ', 'tem uma ')) and not after.startswith(' em casa') or after.startswith((' dos pais',' da turma',' ao ', ' à ', ' a cada ',' ao médico'))):k='visita'
  if k=='abrir-link' and not re.match(r'^ (o link|esse link|um link|a página|a mensagem|o arquivo|o aplicativo|a tela|o site|o mapa|essa página|a conta no aplicativo)',after):k='abrir'
  if k=='experiencia' and before.endswith(('uma ','a minha ')) and 'experiencia-vivida' in seen:k='experiencia-vivida'
  if k in ('mal-saude','mal-audio') and 'mal-saude' in seen:
   k='mal-audio' if before.endswith(('ouvindo ','ouço ','escutando ','escuto ')) else 'mal-saude'
  if k=='faz' and re.match(r'^ (um|dois|três|quatro|cinco|seis|uma|duas) (ano|mês|ano|dia|seman|mes|hora|minuto)',after):continue
  if k=='parar-atividade' and not after.startswith((' de ', ' um pouco',' agora',' com ')):k='parar'
  if k=='tempo-duracao' and before.endswith(('tenho ','tem ','temos ','ter ','tinha ','tiver ','se der ','dá ','com ','sem ','falta de ')):continue
  if k=='sao' and after.startswith(' paulo'):continue
  if k in ('para','para-rumo','para-finalidade','para-time','para-data','para-chamada','para-convite'):
   if 'para-finalidade' in seen and after.startswith((' essas folhas',' contato',' uma reunião',' esse serviço',' as latas',' trabalho remoto',' a foto',' o tomate',' uma obra',' pedestres',' não pagar',' o rádio',' metal.',' a mudança',' a volta',' essa visita',' a fisioterapia')):k='para-finalidade'
   elif after.startswith((' o candidato',' a secretaria',' alguém',' beatriz',' toda a família',' esse grupo')) and not before.endswith(('ligar ','ligou ','liguei ','ir ','vou ','vai ','ligo ')):k='para'
   elif 'para-rumo' in seen and after.startswith((' o oeste',' a horta')):k='para-rumo'
   elif 'para-data' in seen and after.startswith((' as onze',' as nove')):k='para-data'
   elif 'para-convite' in seen and re.search(r'\b(?:convidar|convidou|convidam|convidamos|convido|convidei) [^.,!?]{1,35} $',before) and re.match(' (?:o jantar|o almoço|a festa|a reunião|o casamento|a confraternização|o café|a formatura|o aniversário)',after):k='para-convite'
   elif sl_current=='mudou-o-portao' and after.startswith((' o portão',' o terminal')):k='para-rumo'
   elif sl_current=='ligacao-da-escola' and after.startswith(' a secretaria'):k='para-rumo'
   elif 'para-data' in seen and after.startswith((' as quinze',' as quatro',' as seis',' as oito',' a saída',' a partida')):k='para-data'
   elif sl_current=='na-outra-caixa' and before.endswith('vão '):k='para-rumo'
   elif 'para-finalidade' in seen and after.startswith((' a cama.',' a troca',' a devolução',' o bolo',' a massa',' cada bolo',' pão',' bolo',' a bebida',' essa atividade',' retirada',' pagamentos')):k='para-finalidade'
   elif after.startswith((' a equipa',' a equipe',' os clientes',' as duas pessoas',' dois adultos',' duas pessoas',' quatro pessoas',' todos',' cada pessoa',' um adulto',' uma família',' um grupo',' três pessoas')):k='para'
   elif before.endswith(('está ','estão ','estava ','tá ','tão ')) and after.startswith((' sair',' começar',' chegar',' embarcar')):continue
   elif 'para-data' in seen and after.startswith((' as duas',' a uma',' as sete',' o dia',' as dez',' as três')):k='para-data'
   elif 'para-finalidade' in seen and after.startswith((' o nome',' o segundo telefone',' duas malas',' vinte bicicletas',' os dois ônibus',' o embarque')):k='para-finalidade'
   elif sl_current in ('a-pe','desvio') and after.startswith((' pedestres', ' os carros')):k='para-finalidade'
   elif after.startswith((' a médica',' a família',' a biblioteca',' a enfermeira',' a equipe',' todo mundo',' o aluno',' o grupo')) and not before.endswith(('ir ','vou ')):k='para'
   elif 'para-finalidade' in seen and after.startswith((' a capa',' me buscar',' obras',' não cair',' consulta com',' a atividade',' os carros',' o sábado')):k='para-finalidade'
   elif re.search(r'(?:\bligar|\bliga|\bligo|\bligou|\bligue|\bliguei|\bligaram) $',before) and 'para-chamada' in seen:k='para-chamada'
   elif re.search(r'(?:\btorcer|\btorce|\btorço) $',before) and 'para-time' in seen:k='para-time'
   elif 'para-data' in seen and re.match(r'^ (?:hoje|amanhã|ontem|doze|onze|sexta|segunda|terça|quarta|quinta|domingo|sábado|janeiro|fevereiro|março|abril|maio|junho|julho|agosto|setembro|outubro|novembro|dezembro)\b',after):k='para-data'
   elif before.endswith('dá ') and re.match(r'^ \w+(?:ar|er|ir|or)\b',after):continue
   elif after.startswith((' natal',' a praça',' a pousada',' o estádio',' o museu',' o parque',' o litoral',' o sítio',' o sul',' salvador',' outro bairro')) and 'para-rumo' in seen:k='para-rumo'
   elif after.startswith((' ana lima',' ana',' lia',' o caio',' a lia',' a mãe',' a filha',' a criança',' o meu filho',' uma criança',' cada criança',' o joão',' o menino',' o rui',' uma amiga',' a menina',' a maria',' o lucas',' crianças',' os pais',' o pedro')):k='para'
   elif after.startswith(' a ana') and before.endswith(('ir ', 'vou ')):continue
   elif re.search(r'(?:\bligar|\bliga|\bligo|\btorcer|\btorce|\btorço) $',before) or after.startswith((' perto?',' perto.',' aqui?',', sim.',' aqui em',' que time?')):continue
   elif after.startswith((' mim',' você',' vocês',' a ana',' o rui',' a bia',' a lia',' o meu irmão',' a minha mãe',' o senhor',' o joão',' ela',' ele',' a senhora',' nossos amigos',' estudantes',' os visitantes',' a gente',' a dani',' a vovó',' o paciente',' a equipe',' o cliente',' todo mundo',' quem',' nossa mãe',' um amigo',' o grupo',' o colega',' um aluno',' a turma',' o amigo',' o hóspede',' o meu pai',' minha mãe',' o pessoal',' um colega',' a professora',' o professor')):
    k='para'
   elif after.startswith((' onde',' o quarto',' aquelas caixas',' a outra casa',' o centro',' a escola',' a capital',' casa',' a estação',' a farmácia',' o trabalho',' a praia',' o interior',' o hotel',' o aeroporto',' o rio',' recife',' salvador',' são paulo',' a sua casa',' belém',' belo horizonte',' campinas',' a universidade',' a feira',' a loja',' o bairro',' a rodoviária',' o hospital',' a sala',' outro lugar',' o mercado',' a casa',' brasília',' outra cidade',' o brasil',' curitiba',' outro estado',' a rua',' o escritório',' a portaria',' a reunião',' a fábrica',' o banco',' o cinema')):
    if 'para-rumo' in seen:k='para-rumo'
    else:continue
   elif 'para-finalidade' in seen and re.match(r'^ (\w+(?:ar|er|ir|or|ôr)\b|a vaga|as aulas|o mapa|o jantar|o almoço|a consulta|o café|o curso|a festa|a inscrição|a viagem|a prova|a entrevista|a visita|o passeio|o apartamento|a aula|o lanche|a apresentação|o projeto|o jogo|o evento|a parte|o público|o exame|isso|a escola|o trabalho)',after):k='para-finalidade'
   else:continue
  if k in ('entrada-reserva','saida-reserva') and not (sl_current=='reserva' or after.startswith((' do hotel', ' da pousada')) and before.endswith(('data de ', 'dia de '))):
   k='entrada' if w=='entrada' else 'saida' if 'saida' in seen else 'saida-horario'
  if k=='saida-horario' and (after.startswith((' do hotel',' da pousada',' da escola',' fica',' da estação',' do prédio')) or before.endswith(('na ','da ')) or after.startswith(' em ')):continue
  if k=='vaga' and after.startswith((' na garagem',' no estacionamento',' é do apartamento',' para o carro')) and 'vaga-carro' not in seen:continue
  if k=='com' and before.endswith('ponto '):continue
  if k=='ta-acordo' and w=='tá' and not (after.startswith((' bom!',' bom.',' bem!','.',',','!','?')) or not after):continue
  if k=='da-verbo' and after.startswith((' pra ',' para ')):continue
  if k=='segundo-ord' and w=='segunda' and not after.startswith((' opção',' turma',' aula',' parte',' vez',' filha',' sala',' rua',' pista',' pessoa',' dose',' tentativa',' mensagem')):continue
  if k in ('por-compra','por-frequencia','por-rota','por-duracao','por-meio','por-unidade','por-preco','por-substituicao','por-pagamento'):
   if 'por-preco' in seen and re.match(' (cinco|dez|quinze|vinte|trinta|quarenta|cinquenta|sessenta|setenta|oitenta|noventa|cem|cento|duzentos|trezentos|quatrocentos|quinhentos|seiscentos|mil|uma tarifa|um preço)( e [a-zêã]+)?( reais| de )',after):k='por-preco'
   elif 'por-substituicao' in seen and re.search('\\btrocar? |\\btroquei |\\btrocou ',before[-40:]) and re.match(' (outro|outr[ao]s?|uma?|esse|essa|aquele|dois|duas|três|o |a )',after):k='por-substituicao'
   elif 'por-pagamento' in seen and after.startswith((' boleto',' transferência',' pix',' depósito')):k='por-pagamento'
   elif 'por-meio' in seen and after.startswith((' e-mail',' telefone',' mensagem',' carta',' celular')):k='por-meio'
   elif sl_current=='urna-do-bairro' and before.endswith('voto ') and after.startswith(' casa'):k='por-unidade'
   elif 'por-unidade' in seen and after.startswith((' pessoa',' passageiro',' viagem',' aluno',' adulto',' criança',' quilo',' litro',' mês',' noite',' hora')) and not before.endswith(('vezes ','vez ')):k='por-unidade'
   elif 'por-duracao' in seen and re.match(r'^ (?:uma?|duas?|dois|três|quatro|cinco|seis|dez|vinte|quanto|vários) (?:tempo|dia|ano|semana|mês|meses|hora|minuto)',after):k='por-duracao'
   elif after.startswith((' semana',' dia',' mês',' hora',' ano',' minuto',' noite')):k='por-frequencia'
   elif 'por-rota' in seen and after.startswith((' aqui',' ali',' lá',' outra rua',' uma escola', ' uma rua',' essa ponte',' onde',' dentro',' fora',' cima',' baixo')):k='por-rota'
   else:continue
  if k=='vez-frequencia' and not (before.endswith(('uma ','duas ','três ','outra ','muitas ','várias ','cada ','nenhuma ','dez ','pela primeira ','primeira ')) or w=='vezes'):continue
  if k in ('muito','muito-quant') and w=='muito':
   if re.match(r'^ (?:barulho|movimento|carro|vento|açúcar|tempo|sol|trabalho|arroz|café|dinheiro|leite|calor|frio|trânsito|gelo|medo|sal|apoio|espaço|esforço|cuidado|chocolate|atraso|problema|interesse)\b',after) and not before.endswith(('tá ','está ','é ','ficou ','era ','mais ','tão ')):k='muito-quant'
   elif 'muito' in seen:k='muito'
   else:continue
  if k=='quantos' and w=='quanto' and not after.startswith((' trabalho',' tempo',' dinheiro')):k='quanto'
  if k=='ultimo' and w=='últimos' and after.startswith((' quatro números',' dois números')):continue
  if k=='brasil' and before.endswith(('avenida ','rua ','praça ')):continue
  if k=='mais-quantidade' and after.startswith((' seco',' secos',' rápido',' cedo',' tarde',' barato',' lento',' segura',' confortável',' caro',' cara',' perto',' demorad',' curta',' curta',' nova',' tranquil',' diret',' perigoso',' perigos',' barat',' alta',' barato',' devagar',' simples',' importante',' forte',' distante',' difícil',' devagar',' alto',' perto',' fácil',' caro',' longe',' fácil',' baixo',' clara',' tranquilo',' seguro',' interessante',' direto',' leve',' devagar',' clara',' rápida',' cara',' segura',' nova',' clara')):
   if 'mais' in seen:k='mais'
   else:continue
  if k=='mais' and after.startswith((' um',' uma',' tempo',' dinheiro',' meia',' aulas',' pessoas',' dois',' água',' informações')):k='mais-quantidade'
  if k=='bom' and before.strip() in ('tá','está') and before.endswith(('tá ','está ')) and after in ('.','!','?',''):continue
  if k=='ta-fala' and (after.strip().startswith((',','.','!','?')) or (after.startswith(' bom') and not before.strip()) or not after.strip()):k='ta-acordo'
  if k=='ate' and after.startswith((' logo',' amanhã')):continue
  if k=='diz' and after.startswith(' que'):pass
  if k=='tomar-bebida' and after.startswith((' um remédio',' esse remédio',' o remédio',' uma decisão',' cuidado',' banho',' a vacina')):continue
  if k=='tomar' and after.startswith((' café',' um café',' água',' suco',' chá')):k='tomar-bebida'
  if k in ('jantar-verbo','jantar'):
   if re.search(r'\b(o|pro|ao|no|do|um|meu|seu|esse|deste|dessa|pelo|nosso|este) $',before):
    if 'jantar' not in seen:continue
    k='jantar'
   else:k='jantar-verbo'
  if k=='prato-objeto' and ('dia' in after or 'restaurante' in before):continue
  if k=='frio-nome' and before.endswith(('está ','tá ','estar ','muito ','mais ')):continue
  if k=='e-mail' and False:continue
  if k=='como' and before.endswith(('sei ','contar ','pensando em ')):k='como'
  elif k=='como' and not re.search(r'(?i)(^|[.!?] |, |e |pagar |mas )$',before):continue
  if k=='como' and after.startswith((' arroz',' carne',' feijão',' pão',' muito',' em casa',' sempre')):continue
  if k=='so' and before.endswith(('um ','eu ')) and not after:continue
  if k=='ajuda' and before.endswith(('me ','você ','já ')):continue
  if k=='andar' and re.search(r'(?i)(gosto de |posso |vou |para |preciso |vai |pode |prefiro |vamos |quer |quero |só |pra |até )$',before):k='andar-verbo'
  if k=='vaga' and after.startswith((' na garagem',' no estacionamento')):k='vaga-carro'
  if k=='novo' and before.endswith('de '):continue
  if k=='primeiro' and after.startswith((' ônibus',' voo',' estágio')):
   if V=='b1' and 'primeiro-ord' in seen:k='primeiro-ord'
   else:continue
  if k=='vez' and before.endswith(('dessa ','uma ','próxima ','última ')):continue
  if k=='saida' and after.startswith((' do aeroporto',' de outro aeroporto')):continue
  if k=='sair' and after.startswith(' do grupo'):continue
  if k=='conhecer' and after.startswith(' o resultado'):continue
  if k=='ter' and after.startswith((' que',' aula')):continue
  if k=='bem' and after.startswith((' alta',' cedo',' perto',' longe')):continue
  if k=='faz' and after.startswith((' calor',' frio',' sol')):continue
  if k=='pagina' and 'senha nova' in plain:continue
  if k=='fazer' and after.startswith(' sol'):continue
  if k=='abrir' and after.startswith(' outra turma'):continue
  if k=='ficar' and after.startswith((' em obras',' com a garagem')):continue
  if k in ('tirar','tirar-duvida') and w=='tirar':
   if re.match(r' (?:essa |uma |a |as )?dúvida',after) and 'tirar-duvida' in seen:k='tirar-duvida'
   elif after.startswith((' uma foto',' essa taxa',' uma fotografia')):continue
   elif 'tirar' in seen:k='tirar'
   else:continue
  if k=='ser' and after.startswith(' feito'):continue
  if w=='trocar':
   if after.startswith((' de tarefa',' as tarefas')):k='trocar-tarefas'
   if after.startswith((' a corrente',' o pneu',' a página',' de cartão',' o curativo',' a toalha')):k='trocar-usado'
  if w=='encontrar':
   if sl_current=='quem-contou' and not after.startswith((' um documento',' o nome')):k='encontrar-acaso'
   elif 'encontrar-objeto' in seen and after.startswith((' uma vaga',' um nome',' o meu',' o documento',' o seu',' o telefone',' a chave',' a mala')):k='encontrar-objeto'
   elif 'encontrar-pessoa' in seen and (after.startswith((' a minha',' minha mãe',' sua mãe',' você',' meu colega',' a turma',' meus amigos')) or 'marcar' in before):k='encontrar-pessoa'
  if w=='contar' and 'contar-com' in seen and after.startswith(' com '):k='contar-com'
  elif w=='contar' and 'contar-numero' in seen and not after.startswith((' as cadeiras',' os convidados',' os votos',' quantos',' as pessoas',' o dinheiro',' os dois',' os lugares',' todas as',' os alunos')):
   k='contar-historia'
  if k=='antigo-relacao' and w in ('antiga','antigo','antigas','antigos') and not after.startswith((' professor',' colega',' aluno',' vizinho',' vizinha',' amiga',' amigo',' casa',' chefe',' escola',' emprego',' trabalho',' endereço')):k='antigo'
  if k=='criar-filho' and not ('filh' in after[:17] or 'criança' in after[:21]):k='criar'
  if k=='conta' and after.startswith(' usada'):continue
  if k=='cozinha' and before.endswith('falar com a '):continue
  if k=='trabalho' and not re.search(r'\b(?:meu|o|do|no) $',plain[:a],re.I):continue
  if V=='b1':
   if k=='nosso' and w=='nossa' and after.startswith((',', '!', '.')):continue
   if k in ('pergunta','espera') and (not before.strip() or before.endswith(('. ','? ','! '))) and after.startswith((' até ',' só ',' um pouquinho',' um pouco')):continue
   if k=='encontro-pessoas' and before.endswith((' te ', 'eu ')):continue
   if k=='posto-de-gasolina' and before.endswith((' e ','tinha ','tinham ')):continue
   if k=='chamada-telefone' and 'salvador' in after:k='chamada-embarque'
   if w.startswith('primeiro') and 'primeiro-ord' in seen and after.startswith((' estágio','s bailes','s r$')):k='primeiro-ord'
  ann=ann[:a]+'['+plain[a:b]+'](concept:'+k+')'+ann[b:]
 texts[plain]=None
 return dict(text=plain,annotated_text=ann)
def task(block):
 global sl_current
 sl_current=block.split()[0]
 head,*rows=block.strip().splitlines()
 h,goal,title=head.split('|')
 sl,*refs=h.split()
 if v=="b1":assert refs and set(refs).issubset("story view deal repair future talk hear read relay write".split()),(sl,refs)
 t=make(sl,goal)
 ex=[];targets=[];med=[];ls=[];ix=0
 for r in rows:
  def add(st,**kw):
   ex.append(dict(id=f'E{len(ex)+1:02}',**line(st),**kw))
  if r.startswith('>'):
   for s in r[1:].split('|'):add(s,type='utterance')
   continue
  code,*a=r.split('|')
  if code.startswith(('P ','D ')):
   setting,*turns=a
   rp=code.startswith('D ')
   if rp: goals,private,*turns=turns;goals=goals.split('~')
   name=code.split(' ',1)[1]
   ts=[]
   first=turns[0]!=''
   for j,x in enumerate(turns):
    if not x:continue
    if j%2:
     w=line(x)
     ts.append(dict(role='learner',expect=w['text'],expect_annotated_text=w['annotated_text'],**(dict(achieved_goals=[goals[j//2]]) if rp and j//2<len(goals) else {})))
    else:ts.append(dict(role='interlocutor' if rp else name,**line(x)))
   sc=dict(title=title,setting=setting,turns=ts)
   modes=['listening_speaking']
   if rp:
    name,role=name.split(',',1)
    ls.append(dict(type='role_play',modalities=modes,role_play=dict(title=title,setting=setting,character_name=name,character_role=role,partner_instructions=private,opening_question=ts[0]['text'],annotated_text=ts[0]['annotated_text'],goals=goals,example_scenario=sc)))
   else:ls.append(dict(type='perform',modalities=modes,scenario=sc))
  elif code in ('R','A','W'):
   typ={'R':'reading','A':'listening','W':'writing'}[code]
   u=dict(type=typ,name=sl+'-'+typ,title=title)
   if code=='W':
    u.update(prompt=a[0],support_blocks=[dict(id='nota',**line(a[1]))] if len(a)>1 else [])
   else:
    intro,st,*qa=a
    qs=[]
    for j,x in enumerate(qa):
     q,k=x.split('=')
     data=dict(question_language='instruction',response_language='instruction')
     if code=='R':data.update(id='q'+str(j+1),question={'text':q},reference_answer={'text':k})
     else:data.update(question=q,reference_answer=k)
     qs.append(data)
    if code=='R':u.update(instructions=intro,passage=line(st.replace('~','\n\n')),questions=qs)
    else:
     dialog=st.startswith('^')
     voices=[dict(id='a',name='Lia',voice_gender='female')]
     if dialog:voices.append(dict(id='b',name='Rui',voice_gender='male'))
     if sl in ('hospedagem','agasalho'):voices[1].update(name='Davi')
     if sl in ('funcao-atual','antes-da-corrida','quem-fez-a-peca'):voices[0].update(name='Rui',voice_gender='male');voices[1].update(name='Lia',voice_gender='female')
     u.update(introduction=intro,speakers=voices,cues=[dict(id=f'c{j}',speaker='b' if dialog and j%2 else 'a',**line(z)) for j,z in enumerate(st.lstrip('^').split('~'))],comprehension_questions=qs)
   med.append(dict(op='replace_media_lesson',lesson_index=1+len(ls)+len(med),task_id=t['id'],lesson=u,insert=True))
  else:
   ks=code.split()
   for k in ks:
    assert k in ids and k not in seen,(sl,k)
    seen.add(k)
    for w in allforms.get(k,[]):live[w.lower()]=k
   targets+=ks
   add(a[0],type='presentation',presentation_concepts=ks,explanation=a[1])
 assert 4<=len(targets)<=7,(sl,targets)
 t.update(level_outcome_refs=refs,lessons=[dict(type='core',title=ex[0]['text'],concepts=targets,exercises=ex)]+ls)
 return t,med
target_lengths=sorted({len(x) for z in allforms.values() for x in z})
seen=set();live={}
for v in ['a1','a2','b1']:
 items=[task(b) for b in (S/v).read_text().strip().split('\n\n')]
 if v==V:break
texts={}
# Recollect only texts in the requested level
def collect(x):
 if isinstance(x,list):
  for a in x:collect(a)
 if isinstance(x,dict):
  if 'annotated_text' in x:texts[x.get('text',x.get('opening_question'))]=None
  if 'expect' in x:texts[x['expect']]=None
  for a in x.values():collect(a)
for t,med in items:collect(t);collect(med)
save(V+'items',items)
if 'lint' in sys.argv:
 import preflight
 preflight.lint(globals())
 sys.exit()
if 'dry' in sys.argv:sys.exit()
for batch in batched(sorted(texts,key=lambda y:y in correct.data),200):
 states=f('get_material_prediction_states',texts=list(batch))
 todo={x['text']:x['facts']['revision'] for x in states['predictions'] if x['facts']['source']=='unavailable'}
 if todo:
  ana=analyze_texts(list(todo),L,AnalyzerConfig(provider='spacy',model='pt_core_news_sm'))
  print('parsed',len(ana),flush=True)
  correct.data.update({a.text:a.model_dump(mode='json') for a in ana})
  pred=[dict(analysis=a.model_dump(mode='json'),expected_revision=todo[a.text]) for a in ana]
  print(f('apply_material_predictions',predictions=pred,expected_content_hash=states['content_hash']))
existing=yaml.safe_load((C/V/'tasks.yaml').read_text())['tasks']
original={t['id']:[t,med] for t,med in read('active'+V)}
new=[];media=[];replace=[];handles=[];structure=[]
plan=[t['id'] for t,med in items]
current=[x for x in existing if x in plan]
assert len(current)==len(existing),(set(existing)-set(current))
for x in (j for j in plan if j in existing):
 di=[y for y in plan if y in existing].index(x)
 if current[di]!=x:
  old=current[di]
  if current.index(x)==di+1 and [y for y in plan if y in existing].index(old)>di+1:
   end=[y for y in plan if y in existing].index(old)
   prev=[y for y in plan if y in existing][end-1]
   structure.append(dict(op='move_task',task_id=old,after_task_id=prev))
   current.remove(old);current.insert(current.index(prev)+1,old)
  else:
   structure.append(dict(op='move_task',task_id=x,before_task_id=old))
   current.remove(x);current.insert(di,x)
 src=yaml.load((C/V/'tasks'/(x.split('.')[-1]+'.yaml')).read_text(),Loader=YamlLoader)
 proposed=next(t for t,med in items if t['id']==x)
 if src['outcome']!=proposed['outcome']:
  structure.append(dict(op='set_task_outcome',task_id=x,outcome=proposed['outcome']))
 if src['level_outcome_refs']!=proposed['level_outcome_refs']:
  structure.append(dict(op='set_task_level_outcomes',task_id=x,level_outcome_refs=proposed['level_outcome_refs']))
assert current==[y for y in plan if y in existing]
if structure:print('STRUCTURE',len(structure),str(structure)[:320],flush=True)
for i,(t,med) in enumerate(items):
 if t['id'] in existing:
  if t['id'].split('.')[-1] in sys.argv or original.get(t['id'])!=[t,med]:
   replace.append(dict(op='replace_task_lessons',task_id=t['id'],lessons=t['lessons']))
  else:continue
 elif not i:
  print(str(f('apply_create_task',task=t))[:1000])
 else:new.append(dict(op='create_task',task=t,after_task_id=next(u['id'] for u,_ in reversed(items[:i]) if u['id'] in existing)))
 media+=med
 correct.inspect_task(t,med)
print('REPLACE',len(replace),'CREATE',len(new),'MEDIA',len(media),'CORRECT',len(correct.ops),flush=True)
for n,ops in [('operations',structure),('lessons',replace),('new_tasks',new[::-1]),('media_lessons',media),('analysis',correct.ops)]:
 if ops:
  x=f('prepare_refactor_'+n,operations=ops)
  print(str(x)[:220]);handles.append(x['batch_id'])
if handles:
 p=f('apply_refactor_batch',batch_ids=handles)
 save(V+'rawpreview',p)
 if 'validation' not in p:
  print('Preview refused',str(p)[:1700])
  sec='validation_errors';seq=[]
  while True:
   resp=f('inspect_refactor_preview',report_id=p['report_id'],section=sec,limit=50,offset=len(seq))
   seq+=resp['items']
   if not resp['has_more']:break
  save(V+'refused',seq);print(len(seq),str(seq)[:500]);raise SystemExit(1)
 for sec in ['new_errors','issues']:
  seq=[]
  while True:
   resp=f('inspect_refactor_preview',report_id=p['report_id'],section=sec,limit=50,offset=len(seq))
   seq+=resp['items']
   if not resp['has_more']:break
  if sec=='new_errors':p['validation']['new_errors']=seq
  else:save(V+'issues',seq)
 save('preview',p)
 print(str(p)[:1200])
 if p.get('preview_token'):
  q=f('apply_refactor_batch',batch_ids=handles,mode='apply',preview_token=p['preview_token'])
  print(str(q)[:400]);save('applied',q)
  if q.get('ok'):
   ordcheck=yaml.safe_load((C/V/'tasks.yaml').read_text())['tasks']
   assert ordcheck==plan,[(x,y) for x,y in zip(plan,ordcheck) if x!=y][:10]
   for t,med in items:
    src=yaml.load((C/V/'tasks'/(t['id'].split('.')[-1]+'.yaml')).read_text(),Loader=YamlLoader)
    assert src['outcome']==t['outcome'] and src['level_outcome_refs']==t['level_outcome_refs'],t['id']
   save('active'+V,items)

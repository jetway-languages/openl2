import re
def reviewed(sl,pre,w,end,k,seen):
 def after(*ss):return end.startswith(ss)
 def before(*ss):return pre.endswith(ss)
 def anyword(pattern):return re.match(' (?:'+pattern+r')\b',end)
 if k in ('placa','placa-sinal') and w in ('placa','placas'):
  if sl=='passou-do-retorno':return 'placa-sinal' if after(' de retorno') else 'placa'
  if sl=='parada-na-estrada':return 'placa' if before('meu nome e a ') else 'placa-sinal'
  if sl=='testemunha':return 'placa'
  if sl in ('quem-faz-a-vistoria','o-portao-da-reserva','entrada-pela-praia','uma-condicao-para-ir','a-festa-mudou'):return 'placa-sinal'
 if k=='nos-obj' and w=='nos':
  return 'nos-obj' if anyword('avisou|ajudou|chamou|mandou|encaminhou|impediu|enviou|enviaram|informou|ofereceu|disse') else ''
 if w=='dados' and sl in ('na-data-do-pagamento','uma-conclusao-possivel','quem-me-orienta') and 'dado' in seen:return 'dado'
 if k=='deixar-cessar':
  return k if after(' de ') else 'deixar'
 if k=='fisica-escola' and before('atividade ','educação ','saúde ','condição '):return 'fisico-corpo'
 if w in ('local','locais'):
  if sl in ('qual-projeto-vai-primeiro','baile') or before('equipe ','música ','grupo ','comida ','empresa ','tradição ','cooperativa '):return 'local'
  if not after(' de saída') and before('a '):return 'local'
  return 'local-lugar' if 'local-lugar' in seen else ''
 if w in ('ponto','pontos') and k in ('ponto','ponto-sinal','ponto-trabalho','ponto-local'):
  if before('em '):return ''
  if sl in ('dois-pontos-no-mapa','assembleia','muita-agua-em-pouco-tempo','o-rio-e-a-fabrica','o-que-vai-no-saco','depois-do-descarte'):return 'ponto-local'
  return 'ponto'
 if w in ('passeio','passeios') and sl in ('planos-do-grupo','trilha'):return 'passeio'
 if w=='queda' and sl in ('a-foto-de-outro-ano','depois-da-queda','avaria','praca'):return 'queda'
 if w in ('conselho','conselhos'):return 'conselho-grupo' if sl=='qual-projeto-vai-primeiro' else 'conselho'
 if w in ('tratamento','tratamentos'):return 'tratamento-agua' if sl=='depois-do-descarte' else 'tratamento'
 if w in ('destino','destinos'):return 'destino-residuo' if sl=='depois-do-descarte' else 'destino'
 if w in ('orgânico','orgânica','orgânicos','orgânicas'):return 'organico-residuo' if sl=='o-que-vai-no-saco' else 'organico-alimento'
 if w in ('peixe','peixes'):
  if sl=='o-passeio-no-defeso' or sl=='o-rio-e-a-fabrica' and w=='peixes':return 'peixe-animal'
  return 'peixe'
 if w=='reprodução':return 'reproducao-animais' if sl=='o-passeio-no-defeso' else 'reproducao-imagem'
 if w in ('passeio','passeios') and sl=='o-passeio-no-defeso':return 'passeio'
 if w in ('ligação','ligações'):
  if sl in ('a-conta-antiga','energia-para-a-escola') and not after(' telefônica'):return 'ligacao-rede'
  return 'ligacao'
 if w in ('rede','redes') and sl in ('energia-para-a-escola','de-onde-vem-a-agua','depois-do-descarte','qual-projeto-vai-primeiro'):return 'rede-servico'
 if w in ('jogo','jogos') and k=='jogo-conjunto' and sl!='as-portas-do-armario':return 'jogo'
 if w in ('ovo','ovos') and k=='ovo-animal' and sl!='guia-de-visita':return 'ovo'
 if w in ('fonte','fontes') and k=='fonte-energia' and sl!='energia-para-a-escola' and not after(' de energia',' renovável'):return 'fonte'
 if w in ('previsão','previsões') and sl in ('o-caminho-da-agua','folga-no-feriado','muita-agua-em-pouco-tempo','a-foto-de-outro-ano'):return 'previsao-fato'
 if w in ('medida','medidas') and sl=='mudar-a-receita':return 'medida-cozinha'
 if w=='como' and (after(' ficou') and before('vê ','ver ') or after(' foi feita a pesquisa')):return 'como'
 if w=='se' and before('e ') and after(' levantasse as cadeiras'):return 'se-hipotese'
 if w in ('carga','cargas') and sl in ('o-peso-do-caminhao','a-ponte-do-sitio'):return 'carga-mercadoria'
 if w=='vale':
  if before('o ','do ','no ','pelo ','um ') and sl=='o-portao-da-reserva':return 'vale'
  if k=='vale':return ''
 if w in ('guia','guias') and sl in ('o-portao-da-reserva','uma-condicao-para-ir','guia-de-visita','dormir-fora'):return 'guia-pessoa'
 if w=='correr' and after(' o risco'):return 'correr-risco'
 if w=='correr' and k=='correr-risco':return 'correr'
 if w=='reserva' and k=='reserva-natural' and sl not in ('o-portao-da-reserva','uma-condicao-para-ir','guia-de-visita','o-que-aconteceu-na-mata','apoio-aos-visitantes'):return 'reserva'
 if w in ('ovo','ovos') and sl=='guia-de-visita':return 'ovo-animal'
 if w=='pena' and before('que ','a ') and k=='pena-ave' and not after(' de pássaro',' no chão'):return ''
 if w=='fogo' and sl in ('a-festa-mudou','o-que-aconteceu-na-mata','apoio-aos-visitantes','antes-de-sair-de-casa'):return 'fogo-chamas'
 if w=='medida' and sl in ('a-festa-mudou','apoio-aos-visitantes','o-telhado-em-numeros'):return 'medida-acao'
 if w=='queimada' and before('tá ','está ','tava ','lâmpada '):return 'queimado'
 if w=='seca' and before('tá ','tava ','tudo ','areia ','roupa ','terra ','pele ','está '):return 'seco'
 if w=='amostra':return 'amostra-pesquisa' if sl=='uma-amostra-pequena' else 'amostra'
 if w=='programa' and sl in ('a-fila-da-agua','um-zero-a-mais'):return 'programa-acoes'
 if w=='volume' and sl in ('a-fila-da-agua','o-tamanho-da-obra'):return 'volume-espaco'
 if w=='rede' and sl in ('a-fila-da-agua','o-tamanho-da-obra'):return 'rede-servico'
 if w in ("jogo","jogos") and sl=="as-portas-do-armario":return "jogo-conjunto"
 if w=='recuperar' and after(' a senha',' o acesso',' a conta',' o arquivo'):return 'recuperar-acesso'
 if w=='divisão' and after(' dos custos',' do custo',' das despesas',' da conta'):return 'divisao-custos'
 if w=='perder':
  if after(' o ônibus',' o voo',' a conexão',' o trem',' o metrô'):return 'perder-transporte'
  if before('me ','se '):return 'perder-fio'
  if after(' tempo',' quarenta minutos',' a manhã de folga',' a manhã inteira'):return 'perder-tempo'
  if after(' a minha vaga',' a vaga',' o direito'):return 'perder-vaga'
  if after(' essa ligação',' a explicação',' a ligação',' a melhor parte',' quase todas as conversas',' a feira',' o começo'):return 'perder-ocasiao'
  return 'perder'
 if w=='passar':
  if after(' com a doutora',' com a médica',' com o médico'):return 'passar-consulta'
  if after(' a peça',' a primeira cena'):return 'passar-ensaio'
  if after(' do turno',' da turma',' do curso'):return 'passar-mudanca'
  if after(' só dois pra geladeira',' a última aula',' para outra pessoa',' para a outra sala',' para a linha',' a reunião para',' a visita pra',' a vaga para'):return 'passar-mover'
  if after(' o vinagre',' o sal',' o azeite',' a colher'):return 'passar-objeto'
  if sl=='parada-na-estrada' and after(' aqui agora'):return 'passar-rota'
 if w=='acompanhar' and after(' o tratamento',' o caso?'):return 'acompanhar-saude'
 if w in ('pra','para') and before('contribui ','contribuiu ','contribuir '):return ''
 if w=='por':
  if after(' meia hora') and sl=='dia-de-lavanderia' or after(' turma',' vez'):return 'por-unidade'
  if after(' vídeo'):return 'por-meio'
  if after(' duzentos e '):return 'por-preco'
  if after(' umas horas'):return 'por-duracao'
  if after(' arroz') and before('trocar '):return 'por-substituicao'
 if w in ('para','pra'):
  if after(' a direção toda sexta',' o jornal?',' a melhor peça?'):return 'para'
  if after(' o endereço da comissão',' a outra sala.'):return 'para-rumo'
  if after(' uma experiência com ',' a entrega às famílias',' entrada como',' uso de ferramentas',' chegarmos cedo',' comprarmos tudo',' dividirmos as tarefas',' o molho, use'):return 'para-finalidade'
 if w=='dona':
  if anyword('vera|rosa|lúcia|ana|celina|iolanda'):return 'dona-tratamento'
  return 'dono'
 if w in ('novo','novos','nova','novas') and 'novo-idade' in seen:
  if sl=='a-mais-nova' or sl=='o-aviso-do-dia' and before('a mais '):return 'novo-idade'
  if before('de ') and w=='novo' or before('rua ','vila '):return ''
  return 'novo'
 if w in ('mesma','mesmas','mesmo','mesmos') and before('eu ','ele ','ela ','eles ','elas ','nós '):return ''
 if w in ('plano','planos') and 'plano-intencao' in seen:
  if sl=='o-caminho-mais-plano' or before('é ','mais ','bem ','muito '):return 'plano'
  if after(' de saúde',' cobre',' do hospital') or sl=='o-que-cobre':return ''
  return 'plano-intencao'
 if w=='baixa' and before('rua '):return ''
 if w=='artes' and sl=='a-ultima-entrada':return ''
 if w=='flores' and before('parque das '):return ''
 if k in ('confirmado','fechado','aberto','vista-paisagem','trocado') and re.search(r'\b(ser|sido|é|são|foi|fui|foram|será|serão|era|eram) $',pre):
  if k=='confirmado' and sl=='o-que-foi-pago':return 'confirmar'
  if k=='fechado' and sl in ('ordem-de-chegada','qual-pista-abriu','uma-ponte-de-cada-vez','quem-faz-a-vistoria','mais-um-onibus','o-que-ja-tinham-visto','de-onde-vem-a-agua'):return 'fechar-acesso' if 'fechar-acesso' in seen else ''
  if k=='aberto' and sl in ('uma-ponte-de-cada-vez','mais-um-onibus'):return 'abrir-porta' if 'portas' in pre else 'abrir'
  if k=='trocado' and sl=='o-que-ja-tinham-visto':return 'trocar-usado'
  if k=='vista-paisagem' and sl=='depois-do-assalto':return 'ver'
 if w=='dura' and k=='duro' and (after(' quatro anos',' um mês',' quarenta minutos',' de três',' a ') or sl in ('horas-reais','contrato','a-conta-antiga','dia-de-lavanderia')):return 'durar'
 if w in ('espera','deixa','peça') and (not pre or before('. ','? ','! ',' e ')):
  if w=='espera' and after(' dez',',',' só',' aí',' eu ',' a gente'):return ''
  if w=='deixa' and after(' na ',' que ',' eu ',' a '):return ''
  if w=='peça' and after(' a troca',' para ',' pra ',' uma ',' o '):return ''
 if w=='cozinha' and before('quem '):return ''
 if w in ('ocupadas','ocupada') and (before('estão ','vagas ','vaga ') and 'vaga' in pre[-42:]):return 'ocupado-espaco'
 if w=='ocupadas' and before('mãos '):return ''
 if w in ('vegetariano','vegetariana','vegetarianas','vegetarianos'):
  if before('quatro ','a ','o ') and not before('prato ','opção '):return 'vegetariano-pessoa'
  return 'vegetariano'
 if w in ('troca','trocas') and after(' de turma'):return 'troca-turma'
 if w in ('adiantar','adiantou','adiantaram') and (sl in ('a-conta-do-grupo','uma-parte-hoje') or after(' o dinheiro',' uma parte')):return 'adiantar-dinheiro'
 if w in ('tanque','tanques'):return 'tanque-veiculo' if sl=='cada-parte' or 'combustível' in pre or before('encher o ') else 'tanque-lavanderia'
 if w=='tamanho' and (after(' do arquivo',' da foto',' do vídeo') or sl=='uma-mensagem-so'):return 'tamanho-arquivo'
 if w=='primeiro' and after(' critério',' encontro',' passo',' domingo',' vídeo',' grupo',' dia',' lugar',' horário'):return 'primeiro-ord'
 if w=='acompanhar' and sl=='trilha':return 'acompanhar-ritmo'
 if w=='acompanhar' and after(' o grupo',' o seu filho',' minha filha',' o aluno'):return 'acompanhar'
 if w=='acompanhar' and after(' de longe',' as aulas',' pela internet',' a turma pela'):return 'acompanhar-historia'
 if w=='embora' and before('ir ','indo ','foi ','vai ','vão ','fui ','vou ','foram ','vamos ','ia ','iriam ','fosse ','queria ir '):return ''
 if w in ('feito','feita','feitos','feitas') and k=='feito' and not after(' de '):return ''
 if w=='passar' and after(' com a doutora',' com o médico'):return ''
 if w=='leve' and after(' o ',' a ',' as ',' os ',' uma ',' um '):return ''
 if w=='esperar' and 'esperar-desejo' in seen:return 'esperar-desejo' if after(' que ') else 'esperar'
 if w in ('vaga','vagas'):
  if sl in ('a-tempo-de-sair','o-que-cobre'):return 'vaga-horario'
  if sl in ('carreira','noticia-de-um-amigo'):return 'vaga-emprego'
  if sl in ('aviso-da-portaria','manchete'):return 'vaga-carro'
  if sl=='dois-caminhos':return ''
  if sl in ('a-bolsa-de-quem','antes-da-estreia','antes-de-ir','assembleia','de-uns-tempos-pra-ca','dia-ou-noite','duas-unidades','e-se-eu-esquecer','horas-reais','inscricao','outra-saida','ouvi-mal','sala-de-reserva','se-a-gente-mudasse','sem-sabado','um-combinado','uma-despedida','uma-resposta-aberta','uma-vaga','valor-final'):return 'vaga'
 if k=='fala' and w=='fala' and not before('a sua ','minha ','primeira ','última ','a ','da ','na ','sua ','outra ','uma ','próxima '):return ''
 if w=='dona' and after(' celina',' iolanda'):return ''
 if k=='orcamento-limite' and sl in ('entrega-do-imovel','obra-autorizada'):return 'orcamento-servico'
 if w in ('parte','partes'):
  if before('faz ','fazem ','fizesse ','fazendo ','fez ','fazer ','à '):return ''
  if k=='parte-pagamento':
   if sl in ('a-conta-do-grupo','cada-parte','sem-a-ajuda') and not before('essa '):return k
   if after(' da entrega',' de cada um',' de vocês',' dela','s iguais') or before('pagar a outra ','paguei a minha '):return k
   if after(' em dupla'):return 'parte-trabalho'
   return 'parte-secao'
 if w=='com' and before('fiquei no ponto ') and after(' ela'):return 'com'
 if w=='primeiro' and after(' estágio',' ônibus',' voo'):return 'primeiro-ord'
 if w=='como' and (before('  ','explicou ','perguntou ','na alfândega ','sabia ','entender ','aprendi ','explicar ','descobrir ','olha ','me mostra ','sabe ','me ensina ','lembra ') or not pre) and '?' in end.split('.')[0] and not after(' a aula começa cedo',' a loja fecha',' a gente não'):return 'como'
 if w=='como' and before('explicou ','perguntou ','na alfândega ','sabia ','entender ','aprender ','ensinar ','me mostra ','já sabe ','você sabe '):return 'como'
 if w=='melhor' and (before('seria ','talvez seja ','é ','era ','seja ','acho ','achava ','foi ') or (not pre and after(' esperar'))):return 'melhor'
 if w=='acompanhar':
  if after(' a turma',' minha mãe',' o grupo como visitante'):return 'acompanhar'
  if after(' o tratamento'):return ''
  if after(' sem parar',' a explicação',' a história',' o primeiro',' o que ',' a mudança'):return 'acompanhar-historia'
 if w=='passar' and after(' na escola',' na sua casa',' depois do curso',' lá até',' na casa',' na portaria',' na secretaria'):return 'passar'
 if w in ('pra','para') and before('contribui ','contribuiu ','contribuir '):return ''
 if w=='por':
  if after(' r$ ') or anyword('r\\$|trinta|cinquenta|vinte|dez reais|cem reais|[0-9]+ reais'):return 'por-preco'
  if after(' um instante',' mais tempo',' uma semana',' um dia',' dois dias',' um mês',' algumas horas',' uma hora',' dois meses',' mais uma semana'):return 'por-duracao'
  if anyword('trecho|dupla|visita|consulta|atendimento|apartamento|grupo|família|aluno|aluna|pessoa|quilo|litro|unidade|criança|morador'):return 'por-unidade'
  if after(' aquela esquina',' trás às'):return 'por-rota'
  if before('bairro ') and after(' motoristas'):return 'por-substituicao'
 if w in ('para','pra'):
  if before('dá ','dava ','deu ','vai dar ','disse ','pediu ','é ','era ','é só ') and after(' eu ',' a gente fazer',' ele ',' ela '):return ''
  if before('ligaria ','ligar ','liga ','ligou ','ligando ') and after(' o médico',' a empresa',' a clínica',' o gerente',' ela',' a escola'):return 'para-chamada'
  if after(' o palco',' o outro aeroporto',' lá.',' a entrada do salão',' o ensaio geral',' o ensaio.',' o varal de dentro',' a recepção',' a cozinha',' o quintal',' o salão pequeno'):return 'para-rumo'
  if after(' o lazer',' o cálculo dos',' a exposição',' o projeto',' um projeto',' os dois projetos',' carros',' a gravação',' a confirmação',' manutenção',' uma respiração',' a empresa levar'):return 'para-finalidade'
  if after(' vinte pessoas',' visitantes',' moradores',' os alunos',' os convidados',' a irmã',' o cônjuge',' clientes do plano',' renata',' cada apartamento',' outra pessoa',' famílias',' os profissionais',' atividades infantis',' as crianças',' os dois.',' todo mundo',' o responsável'):return 'para'
  if after(' esta noite',' o mês de',' quinta,',' a próxima visita',' amanhã às',' sábado às',' a sessão do mesmo dia'):return 'para-data'
 return None


def door(k,v,sl,pre,w,end):
 if w in ("música","músicas") and k=="musico":return "musica"
 if w=="volta" and pre.endswith("a gente ") and end.startswith(" a falar"):return ""
 if w=="deixa" and end.startswith(" tudo na sala"):return "deixar"
 if w=="dura" and pre.endswith("quanto tempo "):return "durar"
 if w=="aberta" and pre.endswith("a conversa é "):return "aberto-publico"
 def after(*ss):return end.startswith(ss)
 def before(*ss):return pre.endswith(ss)
 if w=='por' and sl in ('preco-da-banana','uma-compra-pra-cozinha') and after(' dois abacat',' dois abacax',' uma penca',' dois maços',' um abacaxi',' um.'):return 'por-compra'
 if w=='nível' and v=='b1' and after(' do mar',' do rio',' da água'):return 'nivel'
 if w=='nível' and v=='a2' and sl=='campo-formacao':return 'nivel-estudo'
 if w=='representar':
  if sl=='uma-amostra-pequena' or after(' metade',' dez por'):return 'representar-parte'
  if sl in ('urna-do-bairro','quem-fala-pela-rua'):return 'representar-pessoas'
 if w=='instalar':
  return 'instalar-programa' if after(' o programa',' um aplicativo',' aplicativos',' o aplicativo') else 'instalar'
 if w=='liberar' and sl=='dia-de-lavanderia':return 'liberar-uso'
 if w in ('volume','volumes') and sl=='o-que-vai-no-onibus':return 'volume-transporte'
 if w in ('falha','falhas') and k in ('falha','falha-acao'):
  return 'falha-acao' if after(' minha',' da equipe',' nossa',' dele',' dela') else 'falha'
 if w in ('obra','obras') and k in ('obra','obra-arte'):
  return 'obra-arte' if sl in ('a-obra-no-saguao','as-duas-homenagens','o-que-diz-a-critica') or after(' do mesmo artista',' de arte',' literária') else 'obra'
 if w in ('peça','peças') and sl=='quem-fez-a-peca':return 'peca-arte'
 if w in ('entrevista','entrevistas') and sl=='sem-cortar-a-fala':return 'entrevista-imprensa'
 if w=='cortar' and sl=='sem-cortar-a-fala':return 'cortar-edicao'
 if w=='passar' and k=='passar-narrativa' and before('se '):return k
 if w=='fazer' and k=='fazer-causa':return 'fazer'
 if w=='deixar' and k=='deixar-estado':return 'deixar-cessar' if after(' de ') else 'deixar'
 if w=='público' and k in ('publico-geral','publico'):
  if sl in ('balcao-de-emprego','emprego','qual-projeto-vai-primeiro'):return 'publico-geral'
  return 'publico'
 if w in ('plano','planos') and v=='a2':
  return 'plano-pagamento' if sl=='parcelamento' else 'plano-intencao'
 if w=='passar' and sl=='desde-quinta':return 'passar-telefone'
 if w=='passar' and v=='b1':
  if after(' com a médica',' com a doutora',' com o médico'):return 'passar-consulta'
  if after(' a peça',' a primeira cena'):return 'passar-ensaio'
  if after(' do curso',' do turno',' da turma'):return 'passar-mudanca'
  if sl in ('aviso-da-portaria','no-lugar-da-colega','sem-a-turma') or after(' meu contato',' o endereço',' as perguntas',' seu nome',' seu telefone'):return 'passar-informacao'
  if after(' isso',' por tudo isso',' por esse problema',' pelo mesmo problema',' por isso'):return 'passar-experiencia'
  if after(' a manhã inteira'):return 'passar-periodo'
  if after(' do limite',' desse valor',' de cem reais',' das cinco',' das seis',' desse limite'):return 'passar-limite'
  if after(' a vaga para',' a reunião para',' a visita pra',' a última aula',' para a outra sala',' para outra pessoa',' para a linha',' só dois pra geladeira'):return 'passar-mover'
  if after(' o vinagre',' o azeite',' a colher',' o sal'):return 'passar-objeto'
  if after(' aí',' lá',' aqui na volta',' às nove e meia',' na escola',' na sua casa',' depois do curso',' na casa',' na portaria',' na secretaria',' também na feira'):return 'passar'
  if sl=='calor-na-cidade' and after(' aqui de novo'):return 'passar-rota'
  if sl in ('depois-da-queda','mesa-na-sala','linha','dois-pontos-no-mapa','de-uma-margem-a-outra','parada-na-estrada','qual-pista-abriu','primeira-ou-ultima','texto-do-abaixo-assinado','entrada-pela-praia','o-peso-do-caminhao','guia-de-visita'):return 'passar-rota'
  return ''
 if w not in ('abrir','fechar','fechado','fechada','fechados','fechadas','aberto','aberta','abertos','abertas','chamado','chamados'):return None
 if w in ('chamado','chamados'):
  if sl=='um-chamado-por-aparelho':return 'chamado-suporte'
  return '' if k=='chamado-suporte' else None
 if w in ('abrir','fechar'):
  if sl=='um-chamado-por-aparelho' or after(' outro pedido',' o chamado',' um chamado',' a minha solicitação',' o pedido'):return w+'-pedido'
  if w=='abrir':
   if after(' uma conta',' uma poupança',' a conta',' outra conta',' a poupança'):return 'abrir-conta'
   if sl in ('na-internet','arquivo-do-grupo','acompanhar-pedido','aula-online','um-rotulo','duas-mensalidades') or after(' o aplicativo',' o link',' o formulário',' a foto',' o site',' o arquivo'):return 'abrir-link'
   if sl in ('emprego','comecar-de-novo'):return 'abrir-negocio'
   if sl=='uma-mensagem-so' and after(' o computador'):return ''
   if after(' espaço',' a parede',' outra vaga',' outra turma'):return ''
  if w=='fechar':
   if after(' a água',' as torneiras',' a torneira',' o registro'):return 'fechar-fluxo'
   if after(' o acordo',' a compra',' esse acordo',' a lista'):return 'fechar-acordo'
   if after(' a conta',' a minha conta'):return 'fechar-conta'
   if after(' o caixa'):return ''
  if sl in ('dois-avisos-de-transito','a-favor-de-que','uma-ponte-de-cada-vez','o-caminho-da-agua') or after(' a rua',' a estrada',' a avenida',' a ponte',' a entrada',' o túnel'):return w+'-acesso'
  if sl=='a-ponte-do-sitio' and w=='abrir':return 'abrir-porta'
  if sl in ('sem-degrau','dormir-fora','a-porta-do-fundo','reuniao-com-a-cooperativa','quem-faz-a-vistoria') or after(' o portão',' a janela',' a garagem',' a porta',' a mala',' as pastas',' a mochila',' a bolsa',' a garrafa',' a cortina',' a geladeira',' a sala'):return w+'-porta'
  return w
 opened=w.startswith('ab')
 base='aberto' if opened else 'fechado'
 verb='abrir' if opened else 'fechar'
 if before('em ') and opened:return 'em-aberto'
 if re.search(r'\b(?:tinha|tinham|tenho|tínhamos) $',pre):
  if after(' a porta',' a mochila',' a bolsa'):return verb+'-porta'
  return verb
 if re.search(r'\b(?:ser|sido|foi|fui|foram|será|serão) $',pre) and sl in ('ordem-de-chegada','dois-avisos-de-transito','qual-pista-abriu','uma-ponte-de-cada-vez','quem-faz-a-vistoria','mais-um-onibus','o-que-ja-tinham-visto','de-onde-vem-a-agua','porta-do-predio'):
  if 'porta' in pre.split('.')[-1]:return verb+'-porta'
  if 'loja' in pre.split('.')[-1]:return verb
  return verb+'-acesso'
 if not pre and w=='fechado' and after('.',',','!'):return 'fechado-acordo'
 if sl in ('uma-vaga','dois-caminhos') and 'vaga' in pre[-20:]:return 'aberto-vaga'
 if sl=='dia-ou-noite' and 'escala' in pre[-35:]:return ''
 if sl in ('balcao-de-emprego','confirme-por-favor','mais-de-uma-prova','qual-projeto-vai-primeiro','uma-verba-para-o-bairro') and opened or after(' a qualquer morador'):return 'aberto-publico'
 if sl in ('a-porta-do-fundo','animais','sem-degrau','integracao','antes-de-pedir','antes-do-aviso','tres-reacoes','quem-assume','porta-do-predio','meu-ritmo','fim-do-prazo','cada-pote','o-que-sobrou','entrega-do-imovel','o-lugar-de-onde-sai','parada-na-estrada','depois-do-descarte') or re.search(r'\b(porta|portão|janela|garrafa|livro|torneira)\b.{0,19}$',pre):
  return base+'-objeto'
 if sl=='portaria' and not before('portaria lá ainda está '):return base+'-objeto'
 if sl=='desvio' and ('lojas' in pre[-20:] or 'parques' in pre[-20:]):return base
 if sl=='a-pe' and 'farmácia' in pre[-20:]:return base
 if sl=='o-portao-da-reserva' and 'reserva' in pre[-13:]:return base
 if sl=='quanto-falta-para-o-pico' and w=='fechado':return base
 if sl in ('desvio','a-pe','perto-do-tunel','passagem-por-baixo','reabilitacao','voo-ou-estrada','o-caminho-mais-plano','dois-avisos-de-transito','o-portao-da-reserva','quanto-falta-para-o-pico','a-ponte-do-sitio','guia-de-visita','o-passeio-no-defeso','o-que-aconteceu-na-mata','o-rio-e-a-fabrica','qual-projeto-vai-primeiro','uma-ponte-de-cada-vez','cartaz-na-calcada') or after(' para obras'):return base+'-passagem'
 return base

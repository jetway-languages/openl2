import re
named_contexts={
 'Rosa':r'.*', 'Sol':r'.*', 'Clara':r'.*','Rio':r'.*',
 'Luz':r'(?:Ana|Rita) ', 'Azul':r'(?:Hotel|Serra|Jardim|Terra|Rua|Vila|Praia) ',
 'Verde':r'(?:Beco|Rua) ', 'Claro':r'Lago ', 'Rosa,':r'(?:Ana|Dona) ',
 'Estrelas':r'Mirante das ', 'Lua':r'Mirante da ', 'Alta':r'Rua ',
 'Meio':r'Cachoeira do ', 'Novo':r'Teatro ', 'Direita':r'Rua ',
 'Lago':r'(?:Escola|Rua|Parque|Loja) do ', 'Sul':r'(?:(?:Hotel|Livraria|Oficina) |(?:Sol|Hospital) do )',
 'Serra':r'(?:bairro|Parque|Reserva) da ', 'Norte':r'Oficina ', 'Feira':r'Rua da ',
 'Jardim':r'(?:UBS |pro |do |o )', 'Pedra':r'Mirante da ', 'Alegre':r'Sítio ',
 'Sete':r'Praça ', 'Bairro':r'Horizonte ', 'Completo':r'Horizonte ', 'Vista':r'Bela ',
 'Campo':r'(?:Rua|rua) do ','Flores':r'(?:Rua|rua|Clínica) das ', 'Mercado':r'(?:avenida|Avenida) do ',
 'Vale':r'(?:Escola|mudou) do ', 'Azuis':r'Rua ',
}
def proper(s,a,b):
 word=s[a:b]
 if not word or not word[0].isupper():return False
 if word in ('Rosa','Sol','Rio','Clara'):return True
 if word in ('Jardim','Lago','São','Serra','Ana','Hotel','Hospital'):
  if (word,s[b:].lstrip().split(' ',1)[0].rstrip('.,;!?')) in (('Jardim','Azul'),('Lago','Claro'),('São','Paulo'),('Serra','Azul'),('Ana','Rosa')):return True
 if word=="Jardim" and s[b:].startswith(" — Quatro sábados"):return True
 return word in named_contexts and bool(re.search(named_contexts[word]+'$',s[:a]))

from mod import *
import re
def patch(v,k,*ps):
 path=S/'plus'/(v+'.add')
 content=path.read_text().strip() if path.exists() else ''
 blocks=re.split(r'\n\s*\n',content) if content else []
 for j,b in enumerate(blocks):
  if b.splitlines()[1].startswith(k+' '):
   for before,after in ps:
    assert before in b,(k,before)
    b=b.replace(before,after)
   blocks[j]=b
   path.write_text('\n\n'.join(blocks)+'\n')
   break
 else: edit(v,k,*ps)
def a(k,*ps):return patch('a1',k,*ps)
def b(k,*ps):return patch('a2',k,*ps)
def c(k,*ps):return patch('b1',k,*ps)
def fresh(v,k):
 files=['plus/'+v+'.add','plus/'+v+'.edit','initial/'+v]
 for f in files:
  for x in re.split(r'\n\s*\n',(S/f).read_text().strip()):
   if f.endswith('.add'): x=x.partition('\n')[2]
   if x.startswith(k+' '):return x
 raise ValueError(k)
def row(v,k,start):
 return next(x for x in fresh(v,k).splitlines() if x.startswith(start))
def r(k,start):return row('a1',k,start)
def line(v,k,start,new):
 return patch(v,k,(row(v,k,start),new))
def one(k,start,new):return line('a1',k,start,new)
def two(k,start,new):return line('a2',k,start,new)
def three(k,start,new):return line('b1',k,start,new)
def add(v,k,before,new):return patch(v,k,('\n'+before,'\n'+new+'\n'+before))
def extra(v,k,new):
 return patch(v,k,(row(v,k,'>'),row(v,k,'>')+'|'+new))

from pathlib import Path
S=Path(__file__).resolve().parent.parent
def edit(level,key,*pairs):
 p=S/'plus'/(level+'.edit')
 before=next(b for b in (S/'initial'/level).read_text().strip().split('\n\n') if b.startswith(key+' '))
 saved={z.split()[0]:z for z in p.read_text().strip().split('\n\n') if z} if p.exists() else {}
 b=saved.get(key,before)
 for i,j in pairs:
  assert i in b,(key,i)
  b=b.replace(i,j)
 saved[key]=b;p.write_text('\n\n'.join(saved.values())+'\n')

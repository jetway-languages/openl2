import json,asyncio,sys,os,re,logging,yaml
from pathlib import Path
from openl2.mcp.dev_call import call_tool
logging.disable(logging.INFO)
S=Path('/workspace/scratch')
C=Path('courses/cefr/pt-br')
L='pt-br'
def save(n,d): (S/n).write_text(json.dumps(d,ensure_ascii=False,indent=1))
def read(n):return json.loads((S/n).read_text())
def m(n,**kw):
 try:return asyncio.run(call_tool(n,kw))
 except Exception as e:
  save('err.json',kw)
  print(str(e)[:2500])
  raise SystemExit(1)
def c(n,**kw):return m(n,course='pt-br',**kw)

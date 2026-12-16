from native import prompt
from gpu_parity import run
import struct,tempfile,os,hashlib,json
cmd=["./q4trace","-m","main.gguf","--ple-gguf","ple.gguf","--gpu",os.getenv("GPU","2"),"--no-mtp","--kv-fp16","--max-seq","32768","--prefill-chunk","512","--serve-abi"]
a,b=prompt("A",270),prompt("B",270)
def verify(label,ps,enabled=False,path=None):
 fd=os.dup(2)
 with tempfile.TemporaryFile() as f:
  os.dup2(f.fileno(),2)
  try:rows=run(cmd+(["--context-cache"] if enabled else []),[prompt("warm",5)]+ps,100,path)
  finally:os.dup2(fd,2);os.close(fd)
  f.seek(0)
  data=f.read()
 words=list(struct.unpack("<%di"%(len(data)//4),data))
 got=[]
 for n,h,p in rows:
  checked=-words.pop(0) if h else 0
  assert not h or checked>0
  ids,words=words[:len(p)],words[len(p):]
  assert len(ids)==len(p) and min(ids)>=0
  print(json.dumps(dict(label=label,n=n,hit=h,device_bytes_compared=checked,ids=ids)),flush=True)
  got.append((ids,p))
 assert not words
 return got[1:]
with tempfile.TemporaryDirectory() as td:
 cold=verify("off",[a,b,a])
 ram=verify("ram",[a,b,a],True)
 seed=verify("seed",[a],True,td)
 disk=verify("disk",[a],True,td)
 assert cold[0]==cold[2]==ram[0]==ram[2]==seed[0]==disk[0] and cold[1]==ram[1]

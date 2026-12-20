import time,subprocess as sp,struct,json,hashlib,sys,os
from pathlib import Path
from gpu_parity import exchange
def prompt(tag,n):
 return b"<|im_start|>user\n"+tag.encode()+b": Write a long story including every color from this list. "+(b"red blue green yellow "*n)+b"\nWrite at least 500 words.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
def run(mode,work,limit=100):
 cmd=["./qwen35","-m","main.gguf","--ple-gguf","ple.gguf","--gpu",os.getenv("GPU","0"),"--no-mtp","--kv-fp16","--max-seq","32768","--prefill-chunk","512","--serve-abi"]
 if mode!="off":cmd+=["--context-cache"]
 if mode=="disk":cmd=["sh","-c",'exec "$@" 3<store',"bench",*cmd]
 child=sp.Popen(cmd,stdin=sp.PIPE,stdout=sp.PIPE)
 try:
  for i,(tag,n,label) in enumerate([("warm",5,"warmup")]+work,1):
   p=prompt(tag,n)
   cap=3 if i==1 else (24 if n>=900 else limit)
   if label=="disk":
    for f in Path("store").glob("ctx-*"):
     with f.open("rb") as fp: os.posix_fadvise(fp.fileno(),0,0,os.POSIX_FADV_DONTNEED)
   start=time.monotonic()
   kind,ready=exchange(child,0x1001,i,struct.pack("<If",cap,0.)+p)
   ready_t=time.monotonic()
   if kind!=0x1101:raise ValueError((kind,ready))
   count,hit=struct.unpack("<II",ready)
   times=[]; pieces=[]
   for _ in range(cap+1):
    kind,data=exchange(child,0x1002,i)
    t=time.monotonic()
    if kind==0x1103:break
    if kind!=0x1102:raise ValueError(kind)
    pieces.append(data);times.append(t)
   else:raise ValueError("missing END")
   if len(times)<2:raise ValueError("too short")
   digest=hashlib.sha256(b"".join(struct.pack("<I",len(s))+s for s in pieces)).hexdigest()
   row=dict(mode=mode,label=label,tag=tag,n=n,prompt=count,cached=hit,generated=len(times),ttft_ms=1000*(times[0]-start),ready_ms=1000*(ready_t-start),decode=(len(times)-1)/(times[-1]-times[0]),sha=digest,head=b"".join(pieces)[:70].decode(errors="replace"))
   print(json.dumps(row),flush=True)
   if i==1:sp.run(["nvidia-smi","--query-gpu=memory.used,memory.free,temperature.gpu,power.draw","--format=csv"],stdout=sys.stderr)
 finally:
  child.stdin.close()
  if child.wait(timeout=15):raise RuntimeError(child.returncode)
Path("store").mkdir(exist_ok=True)
a=("A",270); b=("B",270); d=("D",263)
if __name__!="__main__":pass
elif sys.argv[1]=="smoke":
 run("ram", [(*a,"seed"),(*b,"switch"),(*a,"ram")],32)
else:
 run("off",[(tag,n,"off") for tag,n in [("S",5),a,b,("F",1010),("L",4010)] for _ in range(3)])
 run("ram",[(*a,"seed")]+[x for _ in range(5) for x in [(*b,"switch"),(*a,"ram")]])
 run("disk",[(*a,"persist")])
 run("disk",[(*a,"disk")]+[x for _ in range(4) for x in [(*b,"evict"),(*d,"evict"),(*a,"disk")]])

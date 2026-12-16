import os,subprocess as sp,sys,time,hashlib,json
from pathlib import Path
from native import prompt
def getids(tag,n):
 raw=sp.check_output(["./qwen35","-m","main.gguf","--ple-gguf","ple.gguf","--raw","--tokenize","-p",prompt(tag,n)])
 ids=[int(x) for x in raw.splitlines() if x.isdigit()]
 assert len(ids)>=4*n-12 and len(ids)<4*n+100,(len(ids),raw[:80])
 return ",".join(map(str,ids))
lines=[getids("warm",5)]
for tag,n in [("S",5),("A",270),("F",1010),("L",4010)]:
 lines.extend([getids(tag,n)]*3)
Path("prompts.txt").write_text("\n".join(lines)+"\n")
print("token counts",[len(l.split(",")) for l in lines],flush=True)
os.environ["LD_LIBRARY_PATH"]=str(Path("engine").resolve())
for name,args in [("ultra-int8",["--max-ctx","131072","--kv","int8","--vram-reserve","1536"]),
                  ("ultra-fp16",["--max-ctx","32768","--kv","fp16","--chunk","4096","--vram-reserve","1536"])]:
 cmd=["engine/strata-q4-lite","--model","ultra.strata","--ple-gguf","ple8.gguf","--device","0",*args,"--prompts","prompts.txt","--gen","100"]
 print(name,cmd,flush=True)
 with open(name+".log","w") as log,open(name+".gpu","w") as data:
  p=sp.Popen(cmd,stdout=log,stderr=sp.STDOUT)
  while p.poll() is None:
   sp.run(["nvidia-smi","--query-gpu=timestamp,memory.used,utilization.gpu,temperature.gpu,power.draw","--format=csv,noheader,nounits"],stdout=data)
   time.sleep(.5)
 print("exit",p.returncode,flush=True)

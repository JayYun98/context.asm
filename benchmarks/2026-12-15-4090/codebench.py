from pathlib import Path
import subprocess as sp, os, hashlib
src=Path('/usr/lib/python3.12/asyncio/base_events.py').read_bytes()
print("source sha256", hashlib.sha256(src).hexdigest(),flush=True)
def ids(txt):
 raw=sp.check_output(["./qwen35","-m","main.gguf","--ple-gguf","ple.gguf","--raw","--tokenize","-p",txt])
 return [int(x) for x in raw.splitlines() if x.isdigit()]
before=ids(b"<|im_start|>user\nReview this Python asyncio source excerpt:\n")
after=ids(b"\nExplain the event loop code above in detail, including error handling, in at least 500 words.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
body=ids(src)
print("tokens",len(before),len(body),len(after),flush=True)
def line(n):
 x=before+body[:n-len(before)-len(after)]+after
 assert len(x)==n
 return ",".join(map(str,x))
p=Path("code-prompts.txt")
p.write_text("\n".join(line(n) for n in [512,1115,4075,16075,1115,4075,16075,1115,4075,16075])+"\n")
print("prompt sha256",hashlib.sha256(p.read_bytes()).hexdigest(),flush=True)
os.environ["LD_LIBRARY_PATH"]=str(Path("engine").resolve())
for name,args in [("code-int8",["--max-ctx","131072","--kv","int8"]),("code-fp16",["--max-ctx","32768","--kv","fp16","--chunk","4096"])]:
 model=name+".strata"
 os.link("ultra.strata",model)
 assert not (Path.home()/".strata"/"q4lite-usage"/(model+".bin")).exists()
 cmd=["engine/strata-q4-lite","--model",model,"--ple-gguf","ple8.gguf","--device","0",*args,"--vram-reserve","1536","--prompts",str(p),"--gen","100"]
 print(cmd,flush=True)
 with open(name+".log","w") as out:
  sp.run(cmd,stdout=out,stderr=sp.STDOUT,check=True)

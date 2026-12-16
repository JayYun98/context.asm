import sys,json
from native import run
if sys.argv[1]=="long":
 for key,n in [("F",1010),("L",4010)]:
  a=(key,n)
  b=("other",n)
  run("ram",[(*a,"seed")]+[t for _ in range(3) for t in [(*b,"switch"),(*a,"ram")]])
  run("disk",[(*a,"seed")])
  run("disk",[(*a,"disk")]+[t for _ in range(2) for t in [(*b,"evict"),("third",n,"evict"),(*a,"disk")]])

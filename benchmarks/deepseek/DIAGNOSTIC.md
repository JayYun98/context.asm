# DeepSeek-V4.1-Flash-1214 UD-Q2_K_XL · RTX 4090 단축 진단

2026-12-20 KST · context.asm `a4ec46e` · Project Maya `e625ac9` · llama.cpp `4fd7910` · Strata `d2f0964`

**한 입력에서 context.asm, Project Maya, llama.cpp가 같은 4개 ID를 생성했다.** context.asm은 프리픽스를 저장해 RAM에서 읽거나, GPU를 왕복한 레코드를 새 프로세스에서 읽은 뒤에도 같은 결과를 냈다. [정식 비교](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/4090-ds41/PLAN.md)에 필요한 전체 파일 검증과 서로 다른 두 프롬프트의 192개 출력 위치 비교는 남아 있다.

## 같은 입력으로 반복한 결과

입력은 BOS와 `1+1=`을 합친 `[0, 19, 13, 19, 31]`, 생성은 `[20, 201, 20, 13]`(문자열 `"2\n2+"`)이다. 입력 ID는 공통으로 고정했다. 탐욕 디코딩, 컨텍스트 4,096, 한 요청씩, CPU 스레드 32개를 지정했다. 추측 디코딩과 프리픽스 재사용을 끄고, 모든 라우팅 전문가를 CPU에서, 주요 밀집 연산을 GPU에서 실행했다.

| 진단 빌드 | 첫 요청 TTFT | 예열 후 TTFT 중앙값 | 예열 후 tok/s 중앙값 (최소–최대) | 일치 위치 |
|---|---:|---:|---:|---:|
| context.asm | 2,604 ms | 175.43 ms | 22.44 (21.10–22.59) | 28/28 |
| Project Maya | 2,459 ms | 166.88 ms | 21.38 (21.26–22.69) | 28/28 |
| llama.cpp | 1,344 ms | 247.29 ms | 12.30 (12.04–17.63) | 28/28 |

각 엔진을 차례로 새로 띄웠다. `READY` 이후 요청을 보낼 때부터 첫 ID를 받을 때까지가 TTFT다. 첫 요청은 예열로 분리했다. 이후 7회 각각 첫 ID부터 마지막 ID까지의 시간으로 **3개** ID의 속도를 구했다. 모델 기동, 원본 다운로드, 프리픽스 복원은 이 속도에 포함되지 않는다. OS 페이지 캐시는 비우지 않았다. context.asm과 Maya는 같은 모델 커널을 사용하며 측정 범위가 겹친다. 이 표로 긴 문맥의 지속 처리량이나 엔진 간 우위를 추정하기 어렵다.

## 체크포인트 검증

- **파일 → RAM → GPU → 파일**: 입력의 마지막 토큰 앞에서 4개를 저장했다. 별도 페이지 캐시 테스트가 디스크에서 다시 연 레코드를 읽고, CUDA로 42회씩 업로드·다운로드했다. 상태 2,733,071바이트, 헤더와 ID를 포함한 v1 레코드 2,733,167바이트가 원본과 같았다. 새 프로세스가 반환 파일에서 4개를 복원한 뒤 4개를 똑같이 생성했다. 이는 명시적인 복사와 재시작 검사다. 추론 중 자동으로 세 계층을 동기화하는 동작은 측정하지 않았다.
- **손상 복구**: 별도 사본의 마지막 비트를 뒤집었다. 첫 요청은 재사용 0개로 다시 계산해 저장했다. 다음 요청은 RAM, 새 프로세스는 파일에서 4개를 복원했다. 세 출력 모두 기준과 같았다.
- **입력 연장**: `1+1=` → `1+1=2` → `1+1=` 순서에서 각각 0, 4, 4개를 재사용했다. 가운데 출력 `[201, 20, 13]`은 캐시를 끈 별도 실행과 일치했다. 마지막 요청도 원래 4개 ID를 재현했다.
- **저장소**: 페이지 공유, 쓰기 시 복사, LRU, 프로세스 강제 종료 6건, I/O 실패 6건, CUDA 복사 실패 시 파일 복구를 검사했다. 컨테이너가 `io_uring` 생성을 거부해 비동기 작업 스레드와 NASM 읽기 경로를 검증했다. 직접 I/O는 저장소 단위 검사에서 확인했다.

## 원본 범위와 제약

[고정한 7개 파일](SHA256SUMS)의 합은 334,793,555,357바이트다. Unsloth 리비전 `d84dcdef7b153330554f89c54070152486b12b8f`에서 헤더와 밀집 텐서를 가져오고, 요청한 전문가 행렬과 Q5_K Engram 행을 원본의 정확한 바이트 위치에 기록했다. 수신 시 HTTP 206, 범위와 길이를 확인했다. 파일을 다시 읽어 범위별 SHA-256을 대조했다. **첫 파일만 전체 해시를 검증했다.** 나머지 파일의 일부 범위에 대한 읽기 검사는 전체 해시를 대신하지 않는다.

최종 합집합은 헤더 외에 4,273개 범위, 23,450,337,260바이트다. 40개 층의 서로 다른 (층, 전문가) 1,192쌍에 대해 gate/up/down 행렬이 모두 있었고, 토큰 ID로 다시 계산한 Engram 행 384개가 모두 있었다. 첫 llama.cpp 실행은 없는 범위를 요청해 종료 코드 86으로 멈췄다. 전문가 39쌍의 원본 행렬을 더 받은 뒤 가중치 다운로드를 다시 차단하고 측정했다.

[검사 로그 발췌](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/4090-ds41/diagnostic-2026-12-20/checks.log)에 실행 파일 해시, CUDA 왕복, 읽기 횟수와 로더 오류가 있다. 원본 context.asm 빌드는 컴파일과 단위 검사에 썼고 생성에는 누락 범위 접근을 막는 별도 진단 빌드를 사용했다. 첫 기동에서 매핑 보호를 켠 상태로 보정 중 종료가 발생해 실행 경로 자동 선택과 사전 적재를 껐다. context.asm과 Maya는 전문가 저장소를 약 149.7 GB로 설정했다. llama.cpp는 CPU mmap과 지연 읽기를 사용했으며 매 요청마다 전문가 행렬과 Engram 접근 횟수를 검사했다.

Strata 원본과 [Q5_K 이식판](strata_q5.py)은 둘 다 0층의 `IQ2_XS / IQ2_XS / MXFP4` 조합을 거부해 생성하지 못했다. 독립적으로 실행한 원본 Engram 자료형 검사는 Q5_K도 거부했다. [Strata 진단 절차](STRATA.md)를 참고한다.

장비는 RTX 4090 한 장(24,564 MiB), 드라이버 595.71.05, CUDA 12.8.93, EPYC 7542였다. 컨테이너의 메모리 한도는 367,015,231,488바이트, CPU 할당량은 약 30.72코어, 파일시스템은 500 GiB였다. NVMe 장치가 보였지만 컨테이너의 물리 디스크 대역폭은 측정하지 않았다.

## 기록 검산

[오프라인 요청 43건](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/4090-ds41/diagnostic-2026-12-20/offline.jsonl)에는 사전 확인, 복원과 장애 시험, 본 측정, 입력 연장이 포함된다. `done[8]`은 재사용한 입력 수다. 서로 다른 출력이 두 종류이므로 170개 위치를 독립 표본으로 해석하지 않는다. 아래 명령은 저장소 루트에서 세 엔진의 측정값을 다시 계산한다.

```sh
make benchmark-data
python3 - <<'PY'
import json, statistics
with open("build/recorded/deepseek/offline.jsonl") as f:
    rows = [json.loads(line) for line in f]
for name in ("replaywarm", "mayawarm", "llamawarm"):
    trials = [r for r in rows if r["name"] == name]
    assert [r["trial"] for r in trials] == list(range(8))
    for r in trials:
        assert r["offline"] and r["done"][8] == "0"
        assert r["input"] == [0, 19, 13, 19, 31]
        assert r["output"] == [20, 201, 20, 13]
    ttft = [r["ttft_ms"] for r in trials[1:]]
    rate = [3000 / r["decode_ms"] for r in trials[1:]]
    print(name, round(trials[0]["ttft_ms"]), round(statistics.median(ttft), 2),
          round(statistics.median(rate), 2), round(min(rate), 2), round(max(rate), 2))
PY
```

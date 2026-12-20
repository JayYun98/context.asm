# RTX 4090 실측 · 2026-12-15

Vast.ai 단일 RTX 4090(24,564 MiB, PCIe 4.0 x16, 드라이버 610.57.04), Ubuntu 24.04 컨테이너, 호스트 메모리 한도 약 171 GiB. GPU 작업은 순차 실행했다. [집계 스크립트](summarize.py)는 저장소 루트에서 `make benchmark-data` 후 `python3 benchmarks/qwen4-baseline/summarize.py`로 실행한다.

**판정:** Strata에서 VRAM을 넘는 본체를 실행했다. context.asm은 RAM과 파일에서 GPU 체크포인트를 복원했지만, 출력 일치 검사를 통과하지 못했다. 두 엔진은 포맷·양자화·출력 길이가 달라 수치를 서로의 가속 배수로 비교할 수 없다.

## Strata: 본체가 VRAM을 넘는 모델

[공개 Ultra 팩](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/tree/7075570aadec5c33168c9295521d032bc2b83c48) Qwen4-35B-A3B-Ultra.strata 28,078,309,376바이트(26.15 GiB), PLE-Q8_0 21,760,423,792바이트(20.27 GiB). 합계 49.84 GB. [v0.2.30의 strata-q4-lite 0.1.79 CUDA 13](https://github.com/Niko1221/Strata/releases/tag/v0.2.30). 다운로드와 SHA-256은 [fetch.sh](fetch.sh), [검증 기록](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/2026-12-15-4090/fetch.log) 참고.

- 두 설정 공통: `--device 0 --vram-reserve 1536 --prompts FILE --gen 100`, 자동 expert 배치, MTP·Loop·비전 미사용. [24GB Ultra 실측 설정](https://github.com/Niko1221/Strata/blob/main/docs/bench-results/2026-12-06-standard-rtx-3090-qwen4-ultra/README.md) 참고.
- INT8: `--max-ctx 131072 --kv int8`, 기본 청크. [배포 인자](https://github.com/Niko1221/Strata/blob/v0.2.30/terminal/tests/data/qwen4/released_argv_0227.json) 참고.
- FP16: `--max-ctx 32768 --kv fp16 --chunk 4096`. [4090 커뮤니티 측정](https://github.com/Niko1221/Strata/blob/main/docs/bench-results/2026-12-04-community-rtx-4090-qwen4-35b-a3b-iq3-xxs-iq3xxs/README.md)의 문맥·KV·프리필 설정을 Ultra 엔진에 맞췄다. 원본 Windows IQ3_XXS + MTP 구성과 다르다. 두 실험은 KV 정밀도 외에도 설정이 다르다.
- [엔진 측정 루프](https://github.com/Niko1221/Strata/blob/v0.2.30/engine/src/q4lite/q4_main.cpp#L945): 매 요청 상태 초기화, greedy 100토큰, 첫 토큰 이후 99구간의 속도. prefill은 엔진 내부 시간(0.01초 단위)으로 클라이언트 TTFT와 다르다. 128K는 설정 상한이며 최대 실측 입력은 16,075다.

### 실제 코드 입력

[codebench.py](codebench.py)가 Python 3.12 asyncio/base_events.py 앞부분으로 작성한 코드 리뷰 요청. 각 설정에 서로 다른 모델 파일명을 써서 기존 expert 사용 기록 없이 시작했다. 512토큰 워밍업 후 세 길이를 순서대로 3회 순환했다. 각 수치는 중앙값이다. [프롬프트 해시와 명령](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/2026-12-15-4090/code.out) · [INT8 원본](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/2026-12-15-4090/code-int8.log) · [FP16 원본](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/2026-12-15-4090/code-fp16.log)

| 입력 토큰 | INT8 prefill 초 | INT8 tok/s | FP16 prefill 초 | FP16 tok/s |
|---:|---:|---:|---:|---:|
| 1,115 | 0.52 | 125.87 | 0.52 | 103.49 |
| 4,075 | 1.53 | 117.89 | 1.12 | 104.92 |
| 16,075 | 6.25 | 110.01 | 4.53 | 98.12 |

INT8은 expert 7,192개(17.65 GiB)를 GPU, 3,048개(5.62 GiB)를 고정 호스트 RAM에 배치했다. FP16은 각각 6,266개(15.75 GiB), 3,974개(7.52 GiB)였다. 실제 라우팅 시 GPU에 이미 있던 비율은 INT8 93.1%, FP16 88.7%. 두 경우 모두 expert 파일 읽기는 엔진 집계상 0회였다. 별도 PLE 테이블은 컨테이너 메모리 잠금 상한 64 KiB 때문에 고정에 실패해 파일에서 읽었다. OS 페이지 캐시가 있어 실제 디스크 읽기량은 알 수 없다.

### 반복 문구 입력

[strata.py](strata.py)에서 네이티브 토크나이저로 같은 색상 목록 프롬프트를 ID로 변환했다. 55토큰 워밍업 제외 후 길이별 연속 3회 중앙값. [INT8](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/2026-12-15-4090/ultra-int8.log) 다음에 [FP16](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/2026-12-15-4090/ultra-fp16.log)을 실행해 FP16은 앞선 expert 사용 프로필을 이어받았다. 두 실행에서 GPU에 있던 라우팅 비율은 98.6% / 99.7%, nvidia-smi 주기 표본 최고치는 22,954 / 23,086 MiB였다. 실제 코드보다 유리한 수치다.

| 입력 토큰 | INT8 prefill 초 | INT8 tok/s | FP16 prefill 초 | FP16 tok/s |
|---:|---:|---:|---:|---:|
| 55 | 0.09 | 123.94 | 0.07 | 132.93 |
| 1,115 | 0.33 | 126.91 | 0.20 | 123.87 |
| 4,075 | 0.88 | 122.34 | 0.70 | 120.50 |
| 16,075 | 3.10 | 117.18 | 2.87 | 114.87 |

## context.asm + llm.asm

- context.asm `e21174f09a55a1e748fbd3a1088b9b79750af85b`, llm.asm `db1c05124aa4dfb250560f8518cd8adb46e703fe`에 [오버레이](../../llm-asm/README.md) 적용. [Unsloth UD-IQ4_XS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ4_XS) 본체 20.52 GB, PLE 11.52 GB. 합은 VRAM보다 크지만 본체는 들어간다. PLE는 호스트에서 읽는다. 이 경로의 캐시는 추론 상태용이며 MoE 가중치 교체는 Strata에서 측정했다.
- `--no-mtp --kv-fp16 --max-seq 32768 --prefill-chunk 512 --serve-abi`, 온도 0. 캐시 사용 시 `--context-cache`, 파일 사용 시 디렉터리를 fd 3으로 전달. 네이티브 장치 번호 2와 CUDA 번호 0은 같은 할당 GPU다. 네이티브 0은 초기화에 실패했다. 워밍업 후 표본에서 21,261 MiB 사용.
- [native.py](native.py), [follow.py](follow.py): 단일 요청, 동일 바이너리. 프로세스별 55토큰 워밍업 1회 제외. 색상 목록을 반복하는 합성 프롬프트. ABI BEGIN 직전부터 첫 TOKEN 프레임 도착까지 TTFT, 첫 프레임 이후 (출력 수−1)/경과 초가 decode다. 55·1,115 입력은 100토큰, 나머지는 24토큰 생성. 중앙값, 캐시 끔 3회, 1,115 히트 각 5회, 나머지 히트 각 3회. 콜드 모델 로딩 제외.

| 입력 | 재사용 | 캐시 끔 ms | RAM ms | 파일 ms | RAM 배속 | 파일 배속 | decode tok/s (끔 / RAM / 파일) |
|---:|---:|---:|---:|---:|---:|---:|---|
| 55 | 0 | 45.79 | — | — | — | — | 174.33 / — / — |
| 1,115 | 1,024 | 191.73 | 88.68 | 200.49 | 2.16× | 0.96× | 168.92 / 169.47 / 169.07 |
| 4,075 | 3,072 | 592.10 | 188.22 | 426.09 | 3.15× | 1.39× | 161.06 / 157.47 / 154.25 |
| 16,075 | 3,072 | 2,790.98 | 2,426.69 | 2,600.05 | 1.15× | 1.07× | 130.47 / 130.58 / 130.82 |

첫 저장 TTFT(각 1회)는 RAM / 파일 순으로 1,115에서 330/443 ms, 4,075에서 794/950 ms, 16,075에서 2,989/3,157 ms였다. 히트 표는 이 비용을 제외했다. 128 MiB 레코드 제한 때문에 이 모델에서 16,075 중 13,003토큰은 다시 처리했다. 파일은 프로세스 재시작 후 첫 복원, 이후 RAM 두 슬롯을 다른 프롬프트로 교체한 뒤 재조회했다. OverlayFS에서 POSIX_FADV_DONTNEED를 요청했지만 페이지 캐시 제거를 보장하지 않는다. 물리 NVMe 직접 읽기 속도로 해석할 수 없다.

### 출력 검증: 전체 일치 실패

1. [계측용 바이너리](trace.py)에서 복원 직후 호스트 원본을 별도로 보관하고 전송 버퍼를 0xA5로 채운 뒤 GPU에서 다시 읽어 비교했다. 1,024토큰 히트에서 RAM과 재시작 파일 경로 각각 87,130,112바이트가 일치했다. 워밍업 유무 두 경우 모두 같았다. 전송 대상 밖 상태와 3,072토큰 레코드까지 검증한 것은 아니다.
2. [워밍업 없음](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/2026-12-15-4090/trace.jsonl)과 [워밍업 있음](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/2026-12-15-4090/warm.jsonl) 모두 RAM 저장 A와 복원 A, 파일 저장 A와 재시작 복원 A는 각 쌍의 ID 100개가 모두 같았다. 하지만 캐시를 끈 A→B→A에서 A끼리 각각 세 번째, 첫 번째 ID부터 달랐다. [check.py](check.py)와 [warmcheck.py](warmcheck.py)의 ID·토큰 조각 전체 비교가 모두 실패했다([trace.err](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/2026-12-15-4090/trace.err), [warm.err](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/2026-12-15-4090/warm.err)).
3. 계측을 뺀 [기본](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/2026-12-15-4090/native.jsonl)·[긴 입력](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/2026-12-15-4090/long.jsonl) 실행에서도 차이가 있었다. 히트 출력의 길이 포함 토큰 조각 SHA-256이 같은 입력의 캐시 끔 3회 중 하나와 일치한 횟수는 아래와 같다. 16,075는 캐시를 꺼도 세 번의 해시가 두 종류였다. 차이가 난 행을 시간 통계에서 제외하지 않았다.

| 입력 | RAM | 파일 |
|---:|---:|---:|
| 1,115 | 5/5 | 5/5 |
| 4,075 | 2/3 | 2/3 |
| 16,075 | 1/3 | 2/3 |

캐시를 끈 기준선 자체가 불안정해 캐시 효과와 엔진 차이를 분리할 수 없다. 이 결과는 출력 동등성을 입증하지 않는다. [후속 실험](../qwen4/REPORT.md)에서 원인을 좁혀 수정하고 다시 측정했다.

## 재현 메모

이 불일치는 수정 전 버전에서 나타났다. 저장소 루트에서 당시 소스만 별도 폴더에 꺼낸다. 두 저장소 모두 Git 이력이 필요하다. `../llm.asm`에는 `db1c051` 커밋이 있어야 한다.

```sh
set -eu
suite="$PWD/benchmarks/qwen4-baseline"
upstream=$(cd ../llm.asm && pwd)
mkdir -p build
work=$(mktemp -d "$PWD/build/qwen4-baseline.XXXXXXXX")
git archive --output="$work/source.tar" e21174f09a55a1e748fbd3a1088b9b79750af85b Makefile src llm-asm tests/gpu_parity.py
tar -xf "$work/source.tar" -C "$work"
cd "$work"
sh llm-asm/install.sh "$upstream"
mkdir -p build/trace run
cp "$suite/trace.py" build/trace/
cp "$suite/trace.sh" .
cp "$suite"/*.py "$suite/fetch.sh" tests/gpu_parity.py run/
```

Linux x86-64에서 방금 만든 폴더를 작업 디렉터리로 사용한다. 도메인은 이 실험의 두 샤드와 설정 전용이다.

```sh
set -eu
make build/context.o
python3 - <<'PY'
from pathlib import Path
import hashlib
Path("llm-asm/context.domain").write_bytes(hashlib.sha256(b"ctx-e21174f/9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832/419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4/fp16-512-no-mtp-32768").digest())
PY
make -s -C llm-asm Q4_DISK=1 test all
sh trace.sh
sha256sum llm-asm/build/disk/qwen35
cp llm-asm/build/disk/qwen35 build/trace/q4trace run/
```

당시 `qwen35`의 SHA-256은 `a2efed1b808f3b547b223cff8acfb0fbc10d3c342ba3339a32f2aa547e2d62b0`이다. `q4trace`는 검증 전용이며 속도 측정에 쓰지 않았다.

GPU 호스트에서 `run/` 폴더로 이동한다. `fetch.sh`는 모델 파일과 엔진을 내려받는다. 아래 `GPU` 값은 장비에 맞게 바꾼다. 각 검사 결과는 이 폴더 안에만 저장한다.

```sh
cd run
sh fetch.sh
export GPU=2
python3 native.py smoke > smoke2.jsonl
python3 native.py bench > native.jsonl 2> native.err
python3 check.py > trace.jsonl 2> trace.err
python3 strata.py > strata.out 2> strata.err
python3 warmcheck.py > warm.jsonl 2> warm.err
python3 follow.py long > long.jsonl 2> long.err
python3 codebench.py > code.out 2> code.err
python3 summarize.py .
```

표본이 작아 p95/p99는 추정하지 않았다. 다중 사용자 처리량, 노드 간 전송, 물리 NVMe 쓰기량, AMD GPU는 이번 측정 범위에 포함되지 않는다.

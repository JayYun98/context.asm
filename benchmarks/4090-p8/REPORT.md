# context.asm P8–P12 · 단일 RTX 4090 실측 (2026-12-15)

이전 [4090 실험](../2026-12-15-4090/REPORT.md)의 캐시 OFF 재현 실패를 먼저 고쳤다. 이번 측정은 두 경로를 구별한다.

- **네이티브 llm.asm + context.asm**: Qwen4-35B-A3B IQ4_XS GGUF + PLE, FP16 KV. P8 출력 동등성, P9 체크포인트 크기, P12 비동기 파일 복원을 확인했다.
- **context-q4 vs strata-reference**: Qwen4-35B-A3B Ultra + PLE-Q8_0, 동일 GPU, 동일 토큰 입력. P10 전문가 배치와 P11 활성 KV 메모리를 비교했다. 두 프로그램 모두 이 프로젝트의 [동일한 생성 루프](../../q4/runner.cpp)로 모델 파일을 직접 연다. [Strata v0.2.30](https://github.com/Niko1221/Strata/tree/v0.2.30/engine/src/q4lite)의 파일 리더·CUDA 연산·라우팅 카운터·KvElastic을 공유한다. 비교 대상은 context.asm의 [NASM 정책](../../src/experts.asm) + [C++ 풀](../../q4/pool.cpp)과 원본 ElasticExperts다. 독립 GPU 커널 간 성능 차이나 Strata 배포 CLI의 속도를 뜻하지 않는다.

## P8 · 재현과 수정

이전에는 GPU에 올린 바이트가 정확해도 A/B/A에서 A의 출력이 바뀌었다. 이번 장비에서도 캐시를 끄고 A를 일곱 번 넣은 [기존 바이너리](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/4090-p8/results/original.txt)에서 16토큰 출력 해시가 3개로 갈렸다. 계측을 넣은 짧은 비교가 우연히 통과한 경우도 있었다.

레이어별 체크섬을 좁혀 보니 [PLE 게이트 출력부터](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/4090-p8/results/oldstage.txt) 달랐다. 입력은 같았다. SM89에서 `k_ple_gate_bcast`의 R28 상수 쓰기 바로 뒤에 FMAX가 읽는 지점의 대기를 4에서 6으로 늘렸다. [게이트 수정 단독](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/4090-p8/results/onlyple.txt)으로 재현이 멎었고 [호스트 수정만](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/4090-p8/results/host.txt)으로는 남았다. 별도로 그래프 생성·재사용의 1,024 경계와 실제 attention 분기의 512 경계를 512로 통일했다. [최종 패치](../../llm-asm/parity.patch)는 설치된 사본에만 적용한다. 이전 패치로 생성한 파일은 새 네임스페이스로 격리한다.

- [최종 비계측](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/4090-p8/results/final.txt): A/B/A/A/A/A/A/A에서 A 7회 출력 조각이 일치했다.
- [시작 직후](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/4090-p8/results/check-final.jsonl)와 [워밍업 후](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/4090-p8/results/warm-final.jsonl): 캐시 OFF, RAM, 파일 저장, 재시작에서 100개 생성 ID 및 조각을 비교했다.
- [긴 입력 포함 27개 요청](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/4090-p8/results/native-final.jsonl): 매 요청 100개 ID를 기록하고 같은 태그마다 전체 ID와 토큰 조각을 비교했다. 10번의 히트마다 호스트 스테이징을 0xA5로 덮고 GPU에서 다시 읽어 체크포인트 본문 전체를 바이트 단위로 대조했다. 첫 S는 별도 짧은 프롬프트다. 전체 어휘 로짓의 비트 동등성이나 다른 GPU·샘플링·MTP에 대한 검증은 아니다.

## P9·P12 · 체크포인트 크기와 실제 파일 읽기

기존 128MiB 고정 상한을 모델 차원과 최대 시퀀스 길이에 따른 [가변 크기](../../llm-asm/async.md)로 바꿨다. FP16, max_seq=32,768, 512토큰 단위다. 같은 길이에 대해 RAM, 프로세스 재시작 후 파일, 비동기 승격 후 RAM 경로가 같은 길이를 복원했다.

| 입력 | 복원 토큰 | GPU 재대조 바이트 | md0 읽기 바이트 | 접수 ms | 접수 시작 → RAM 반영 ms |
|---:|---:|---:|---:|---:|---:|
| 1,115 | 1,024 | 87,130,112 | 87,171,072 | 21.72 | 339.35 |
| 4,075 | 3,584 | 139,558,912 | 139,673,600 | 26.30 | 465.65 |
| 16,075 | 15,872 | 391,217,152 | 391,315,456 | 30.01 | 1,280.26 |

[측정 코드](native_gate.py)는 파일별 DONTNEED 후 PREFETCH를 보내고 POLL 완료까지 잰다. 접수에는 토큰화와 fork, 완료에는 파일 읽기·검증·RAM 복사가 들어간다. 각 길이 1회다. cgroup io.stat의 md0(9:0) 읽기와 두 Samsung NVMe(259:5, 259:6)의 합이 일치했다. 상하위 장치를 중복 합산하지 않았다. GPU 복원과 첫 토큰까지의 시간은 이 표에 포함되지 않는다. 쓰기는 동기식이다.

## P10·P11 · VRAM보다 큰 모델

[Ultra 본체](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/tree/7075570aadec5c33168c9295521d032bc2b83c48)는 28,078,309,376 B(26.15 GiB)로 RTX 4090의 24,564 MiB(23.99 GiB)를 단독으로 초과한다. PLE 21,760,423,792 B를 합치면 파일은 49.84 GB다. expert 10,240개의 원본 24,987,566,080 B를 고정 호스트 RAM에 놓고, 자주 쓰는 expert를 VRAM에 복제한다. 나머지는 GPU가 호스트 메모리에서 읽는다. 디스크에서 매 토큰마다 가중치를 읽는 구조는 아니다.

| 설정 | 최대 컨텍스트 | prefill chunk | VRAM 여유 설정 | 실행 순서 |
|---|---:|---:|---:|---|
| INT8 KV | 131,072 | 1,024 | 1,536 MiB | context → Strata |
| FP16 KV | 32,768 | 4,096 | 1,536 MiB | Strata → context |

- [입력 구성](prompts.py): Python 3.12 asyncio/base_events.py 코드 리뷰. [검증 입력](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/4090-p8/results/gate.csv)과 [속도 측정 입력](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/4090-p8/results/bench.csv)을 두 실행 파일에서 공유했다. 최대 실측 길이는 16,075토큰이다. 128K는 설정 상한이다.
- [실행 조건](compare.py): 각 프로그램을 새 프로세스로 시작한다. 장치 0, 동일 Ultra·PLE, STRP 순서, 동일 logits 버퍼 16행, 외부 사용 기록 미사용, 요청마다 KV 초기화. 프로세스 내에서는 expert 배치가 학습되며, 프롬프트 접두사 재사용은 양쪽 모두 끈다. 512토큰 워밍업 1회 뒤 1,115 → 4,075 → 16,075를 5회 순환한다. 길이마다 같은 입력을 반복하므로 새로운 요청만 들어오는 경우로 일반화할 수 없다.
- 1개 요청은 greedy 100토큰 고정이다. 엔진 prefill은 첫 ID 결정까지, decode는 이후 99개 ID 생성 속도, 전체는 초기화부터 100번째 ID까지다. 모델 로드·토큰화·서버 네트워크는 제외한다. 비교는 설정 안에서만 한다. INT8과 FP16 사이에 같은 ID를 요구하지 않는다.
- [장비·바이너리](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/4090-p8/results/environment.txt): Vast.ai, Ubuntu 24.04, CUDA 12.8.93, 드라이버 610.57.04, 450W, 컨테이너 RAM 한도 약 171 GiB. 중간에 인스턴스가 정지했다. INT8 한 쌍은 PCI A1:00.0, FP16 한 쌍은 [재시작 후](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/4090-p8/results/resume.txt) 같은 호스트의 PCI 01:00.0에서 사전 검증부터 다시 측정했다. 끊긴 FP16 실행을 섞지 않았다. 시간당 요율은 같았다.

### 측정 결과

아래는 5회 중앙값이다. 대괄호는 최솟값~최댓값, 차이는 두 중앙값 비율이다. 동일 설정 안에서 순차 실행했으므로 클럭·다른 호스트 부하와 순서 효과가 남는다. 독립적인 성능 우위의 증명으로 해석하지 않는다.

| KV | 입력 | context.asm tok/s | Strata tok/s | 차이 | prefill 초 C / S | 전체 초 C / S |
|---|---:|---:|---:|---:|---:|---:|
| INT8 | 1,115 | 128.17 [108.52–128.53] | 120.59 [98.79–120.98] | +6.29% | 0.531 / 0.553 | 1.307 / 1.386 |
| INT8 | 4,075 | 125.52 [117.77–126.04] | 113.66 [104.11–114.84] | +10.43% | 1.535 / 1.588 | 2.321 / 2.460 |
| INT8 | 16,075 | 116.20 [113.48–116.63] | 106.37 [100.78–106.75] | +9.24% | 6.154 / 6.542 | 7.007 / 7.473 |
| FP16 | 1,115 | 110.40 [96.42–111.01] | 102.92 [90.62–104.44] | +7.27% | 0.528 / 0.525 | 1.435 / 1.509 |
| FP16 | 4,075 | 122.17 [109.97–122.58] | 107.17 [99.84–108.58] | +14.00% | 1.119 / 1.119 | 1.929 / 2.052 |
| FP16 | 16,075 | 102.07 [101.92–102.35] | 98.56 [91.87–98.73] | +3.56% | 4.533 / 4.602 | 5.501 / 5.607 |

**동등성**: 사전 검증 2 × 400개, 본 측정(워밍업 포함) 2 × 1,600개, 총 4,000개의 대응 ID가 모두 같았다. 같은 설정 내에서 검증과 본 측정, 매 반복의 100개 전체를 재대조했다. 서로 다른 출력 접두부만 비교하거나 조기 종료한 행은 없다.

| 실행 로그 | 시작 시 expert VRAM / RAM 전용 개수 | VRAM에서 처리한 호출 | 교환 수 | VRAM 관측 최대 MiB |
|---|---:|---:|---:|---:|
| [INT8 context](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/4090-p8/results/bench-int8-context-q4.log) | 7,195 / 3,045 | 94.3% | 9,419 | 22,784 |
| [INT8 Strata](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/4090-p8/results/bench-int8-strata-reference.log) | 7,217 / 3,023 | 93.6% | 9,754 | 23,086 |
| [FP16 context](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/4090-p8/results/bench-fp16-context-q4.log) | 6,269 / 3,971 | 89.4% | 4,596 | 23,038 |
| [FP16 Strata](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/4090-p8/results/bench-fp16-strata-reference.log) | 6,291 / 3,949 | 89.2% | 4,671 | 23,086 |

VRAM은 nvidia-smi 약 1초 간격 표본이다. 시작 배치는 양쪽의 정렬·크기별 정책 차이로 조금 다르다. context는 최초 용량보다 많이 돌아온 메모리를 드라이버에 반환하고 Strata는 일부를 expert 영역으로 흡수한다. 기본 조건에서는 context가 expert 메모리를 빌려줄 필요가 없었다. 따라서 속도 차이를 특정 교환 정책 하나나 비동기 파일 캐시의 효과로 해석할 수 없다.

### 강제로 KV 공간을 확보한 경우

[별도 부하](pressure.py)에서는 FP16의 여유 설정을 1,024 MiB로 줄였다. [원본](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/4090-p8/results/pressure.log)에서 12,288과 16,075 위치에서 각각 40개씩, 총 80 × 2 MiB = **160 MiB**를 expert 풀에서 빌렸다가 80개를 돌려받았다. 4개 요청의 400개 ID가 기본 설정 Strata와 같았다. 반납 후 다시 보낸 1,115토큰 요청도 이전과 100개가 같았다. 이 실행은 속도 표에서 제외했다.

### 읽기와 생성이 실제로 겹치는지

[비계측 실행](overlap.py)에서 긴 입력의 파일 읽기를 요청한 뒤 짧은 입력의 첫 토큰을 받았을 때 POLL은 아직 대기 중이었다. [결과](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/4090-p8/results/overlap.json) 기준, 제출 시작 후 24.35ms에 접수, 616.49ms에 짧은 입력의 100토큰 생성 종료, 1,073.11ms에 RAM 승격을 확인했다. 전용 임시 디렉터리의 원본 파일을 지운 후에도 다음 입력에서 15,872토큰을 복원했다. 두 출력의 토큰 조각 해시가 앞서 기록한 기준과 같았다. 실제로 겹쳐 실행됐다는 확인용 1회이며, 절감 시간의 추정치는 아니다.

### 기존 경로에 미치는 영향

Linux x86-64 `make test integration` 통과. 기존 ABI의 캐시 비활성화·샘플링 우회, 손상 파일 폴백, 예약 읽기와 취소, 스케줄러 및 TCP 회귀를 포함한다. [128 MiB 초과 전송](../../tests/test_pipeline.py)은 기존 ctx-peer에서 미스가 나던 상황을 재현한 뒤 상한을 코어와 공유하도록 바꿔 통과했다. 이 부분은 Linux 루프백과 모의 DMA이며, 실장비 간 RDMA 검증은 아니다. GPU에서 사용한 코어와 최종 로컬 코어의 .text SHA-256은 모두 `33537edba696dec9bfd46dad67ae6208c94d2fe4e15fcc09dbf69bc639ed6f07`이다.

## 재현

원본 로그 재검증은 저장소 루트에서 `make benchmark-data` 후 `python3 benchmarks/4090-p8/summarize.py`로 실행한다. 이 명령은 GPU나 네트워크가 필요 없다. [환경과 해시](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/4090-p8/results/environment.txt)와 [재시작 시 해시](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/4090-p8/results/resume.txt), [파일별 SHA-256](fetch.sh), [입력 생성 기록](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/4090-p8/results/prompts.log) 참조. 다운로드 한 건은 중단 후 재개해 [완료](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/4090-p8/results/main.log)했다. [나머지 파일](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/4090-p8/results/fetch.log)과 [PLE-Q8](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/4090-p8/results/ple8.log)도 SHA-256을 확인했다.

실측을 반복할 때는 빈 작업 디렉터리를 사용한다. Linux x86-64, Python 3.12, NASM, binutils, make, git, patch, openssl, curl, CUDA 개발 도구, CMake, Ninja, C++20 및 libzstd 개발 파일이 필요하다. [llm.asm 준비](../../llm-asm/README.md)와 [빌드 조건](../../q4/README.md) 참고. 수십 GB의 실제 다운로드와 고정 RAM 할당이 발생한다.

```sh
# 저장소 루트, sibling llm.asm에 고정 커밋이 있어야 함
set -eu
repo=$PWD
work="$repo/build/4090-replay"
sh llm-asm/install.sh
make test integration
# fetch.sh의 고정 GGUF 두 파일 해시를 빌드 네임스페이스에 포함
{
  awk '/^get (main|ple)\.gguf / {print $2,$4}' benchmarks/4090-p8/fetch.sh
  sha256sum llm-asm/context_q4.inc llm-asm/*.patch build/context.o
  echo 'db1c051 sm89 chunk=512 fp16 imma max_seq=32768 no-mtp replay'
} > llm-asm/build/identity
openssl dgst -sha256 -binary llm-asm/build/identity > llm-asm/context.domain
make -B -C llm-asm Q4_DISK=1 test all
sh benchmarks/4090-p8/prepare.sh "$work"
cd "$work"
sh fetch.sh
cmake -S "$repo/q4" -B out -G Ninja -DSTRATA="$work/Strata-0.2.30" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DQ4LITE_CUDA_ARCH=89
cmake --build out -j 8 --target context-q4 strata-reference
# CUDA 0과 일치하는 llm.asm의 PCI 순서 인덱스를 직접 지정
GPU=0 sh run.sh
```

[prepare.sh](prepare.sh)는 정상 바이너리를 보존하고 별도 계측 바이너리를 만든다. [run.sh](run.sh)는 완료된 실험을 새 디렉터리에서 재현하는 순서다. 원래의 진단용 중간 패치, 중단된 실행이나 인스턴스 제어를 반복하지 않는다. 네이티브 계측은 최대 1 GiB의 비교용 버퍼를 사용한다. GPU 메모리 여유에 따라 강제 대여가 일어나지 않으면 해당 검사는 실패한다.
## 임대

2026-12-15 20:23~21:04 KST. Vast.ai 작업용 인스턴스 1대, 반납 직전 경과 2,466초. RTX 4090 + 130GB 디스크 $0.347778/시간, 송수신 각각 $0.130208/100GB. 경과 전체에 같은 요율을 적용한 $0.238과 확인된 파일 다운로드 81.93 GB 약 $0.107을 합하면 **약 $0.35**다. 중간 정지 및 재개, 추가 패키지·이미지·재전송 트래픽이 있어 추정치이며 정산액은 확인되지 않았다. 삭제 후 동일 ID 또는 작업 라벨로 조회된 활성 인스턴스는 0대였다.

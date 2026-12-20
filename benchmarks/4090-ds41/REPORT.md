# DeepSeek-V4.1-Flash-1214 UD-Q2_K_XL · RTX 4090

**2026-12-20 KST · [실제 가중치 일부를 사용한 진단](diagnostic-2026-12-20/README.md).** context.asm, Project Maya, llama.cpp의 생성 ID 4개가 같았다. 체크포인트를 CUDA로 왕복한 뒤 새 프로세스에서도 같은 출력을 얻었다. 아래 12월 17일 기록과 별개의 실행이다. 7개 파일의 전체 해시 검증과 192개 위치 비교는 남아 있다.

## 12월 17일 최초 실행

2026-12-17 KST. **미측정.** 전체 모델을 검증하거나 로드하기 전에 Vast.ai 스팟 인스턴스가 정지했다. 사용자의 요청으로 인스턴스와 임시 디스크를 반납했다. [사전 계획](PLAN.md)에서 정한 20 tok/s는 목표치다. 이번 실행에서 생성한 1214 토큰은 없다.

| 엔진 | 4090에서 확인한 범위 | 전체 토큰 동등성 | TTFT / tok/s |
|---|---|---|---|
| context-ds41 | CUDA 실행 파일 링크, 전문가 저장소 단위 검사 | 미측정 | 미측정 |
| Project Maya 1.2.21 | 원본 maya-ds4 링크 | 미측정 | 미측정 |
| llama.cpp | llama-ds41 CUDA 비교 실행 파일 링크 | 미측정 | 미측정 |
| Strata 0.2.13 | 원본 strata-dsv41 링크. Q5_K Engram은 로더 지원 범위 밖 | 해당 없음 | 해당 없음 |
| Strata 0.2.13 + Q5_K | 별도 CUDA 실행 파일 링크. 원본과 구분 | 미측정 | 미측정 |

공통 연산 코어: context-ds41은 Project Maya의 DeepSeek 모델·라우팅·CUDA/CPU 커널을 링크한다. context.asm은 입력·생성 루프, 체크포인트, 캐시 예산과 디스크 읽기를 담당한다. 독립적으로 다시 작성한 CUDA 수학 커널의 비교가 아니다. [Strata 로더 근거](STRATA.md)와 [호환판 변경](strata_q5.py)을 참고한다.

## 장비와 파일

- Vast.ai 66389965, 4090 한 장(24,564 MiB, 450 W), 드라이버 610.57.04, CUDA 12.8.93, Ubuntu 24.04. 컨테이너에서 읽은 `memory.max=519009468416` (약 483.4 GiB), `cpu.max=12287999 100000`, nproc 128. 할당 디스크 540 GiB, 장치 259:4 Hanye HE80-4TGHS NVMe. 컨테이너 파일시스템은 overlay.
- [Unsloth 원본 7개](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/d84dcdef7b153330554f89c54070152486b12b8f/UD-Q2_K_XL), [기대 SHA256](SHA256SUMS). 7번 헤더에서 `per_layer_token_embd.weight`, 타입 13(Q5_K), [256, 768022850] 확인. 18:28 KST 마지막 관찰값은 약 253 GiB. 별도 SHA256 대조에서 확인한 완료 파일은 1·3·5·6번이다. 파일 크기나 헤더 확인을 완전한 다운로드로 집계하지 않았다.
- 18:29 KST에 SSH가 끊겼고 Vast가 exited/stopped를 반환했다. 가용 잔액은 0 이하였으나 상태 메시지는 정지 원인을 밝히지 않았다. 재대여·추가 입찰 없이 삭제했고 ID와 라벨로 조회한 잔존 인스턴스 수는 0이다.
- 반납 직후 조회된 비용(USD): GPU 0.166, 디스크 0.065, 수신 267.000 GB 3.477, 송신 1.490 GB 0.019, 합계 **3.727**. 미반영 청구분은 포함하지 않는다.

## 검증 범위

- 리눅스 amd64의 [기존 테스트 로그](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/4090-ds41/core-integration.log): `make test integration` 통과. 원격에서는 llm.asm 설치본이 없어 integration을 시작하지 못했다. 준비된 설치본으로 로컬 Linux 컨테이너에서 다시 실행했다.
- 4090 호스트에서 liburing 초기화는 -1(EPERM). 여러 추측 읽기를 한 번에 꺼내면 필수 읽기 순서를 위반했다. 한 슬롯의 세 행렬만 묶고 추측은 하나씩 처리하도록 바꾼 뒤 원본 `ds4_store_test`가 통과했다.
- **GPU 반납 전 빌드 이후의 변경**: Linux NASM pread64와 Engram 행 읽기를 연결했다. 이 버전의 호스트 C++ 컴파일, NASM 오류 처리, 전문가 저장소는 로컬에서 검증했다. 최종 CUDA 재링크와 GPU 모델 로드, 체크포인트 복원은 미검증이다.
- QEMU x86-64 Linux 6.8.0-155 게스트에서 `test_ring.cpp`는 정상 읽기, 짧은 읽기, EOF, 큐 재사용, NASM 행 읽기를 통과했다. 같은 전문가 저장소 검사는 게스트와 io_uring이 차단된 컨테이너에서 모두 `ALL OK`였다. 게스트의 테스트 파일은 실제 NVMe 성능 근거가 아니다.
- [llama.cpp CPU 프로토콜 로그](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/4090-ds41/tiny-llama.log)는 작은 합성 모델에서 오류 거부 및 동일 입력 32개 ID 재생성만 확인한다. Strata 원본은 합성 헤더로 Q5_K 거부를 확인했다. 실제 모델에서 거부 메시지를 확인한 것은 아니다.
- `python3 -B benchmarks/4090-ds41/test_compare.py -v` 통과. 마지막 ID 차이, 짧은 출력, 입력 불일치와 예상하지 않은 캐시 재사용을 검사한다. 그 밖의 원격 로그는 회수하지 못했다.

## 재현 절차 (미완주)

빈 Ubuntu 24.04 CUDA 12.8 개발 컨테이너에서 저장소를 `app/`으로 준비한다. `prepare.sh`는 패키지를 설치하고 고정된 업스트림들을 빌드한다. `fetch.sh`는 약 335GB를 받는다. 아래 절차 자체는 서버를 임대하지 않는다.

```bash
b=app/benchmarks/4090-ds41
bash "$b/prepare.sh"
bash app/ds41/test.sh ctx
bash "$b/fetch.sh" weights
bash "$b/run.sh" results
python3 "$b/compare.py" results
```

[실험 조건](PLAN.md)대로 같은 입력 ID를 사용한다. 출력은 각 프롬프트당 32개, 첫 ID까지의 벽시계 시간과 나머지 31개 ID 속도다. 2개 프롬프트 × 3회로 192개 위치를 비교한다. 체크포인트 실험은 별도다. llama.cpp의 레이어 단위 GPU 배치는 나머지 실행 파일의 전문가별 배치와 다르다. Strata 원본의 실패는 실행 성능으로 집계하지 않는다.

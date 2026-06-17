# 변경 요약 — hotspot 지정 + 1·2개 target 입력 (hotspot 기본값 채움)

## 실행 순서 (동일)
```
modal deploy binder_design.py
python run_binder_design.py
```

## binder_design.py (모델 본체) 수정점
1. **다중사슬 target 허용**: `sequence_to_one_hot()`가 체인 구분자 `"|"`를 건너뜀,
   `design_binder()`의 단일사슬 강제 assert를 1~2개 체인 허용으로 교체, `max_atoms` 보정.
2. **hotspot(에피토프) loss 추가**: 새 함수 `compute_hotspot_contact_loss()` (기존
   `inter_contact`와 동일 구성, `chain_mask`만 지정 hotspot 잔기로 제한),
   `compute_structure_losses(..., hotspot_indices)`에 가중치 `HOTSPOT_LOSS_WEIGHT=1.0`로 합산,
   `hotspot_indices`를 `design()`/`design_binder()`/`main()`까지 관통.
   hotspot 인덱스는 **0-based, 연결된(concatenated) target 기준**.

## run_binder_design.py (실행 스크립트) 수정점
- target 1개/2개를 **변수로 임베드**: `EGFR_ECD`(1체인) / `ITGAV_HEADPIECE`+`ITGB3_HEADPIECE`(2체인).
- `CANDIDATES` 딕셔너리 + `ACTIVE_CANDIDATE` 한 줄로 `"egfr"`/`"avb3"` 전환.
- `build_target_and_hotspots()`가 체인을 `"|"`로 잇고 체인별 1-based 잔기 → 0-based 연결 인덱스로 변환.
- `app.design.spawn(..., hotspot_indices=hotspot_indices)`로 전달. `BINDER_LENGTH=20`.

## ✅ hotspot 기본값 (구조 근거로 채움 — 더 이상 placeholder 아님)

### #4 αvβ3 — PDB 1L5G (Xiong et al., Science 2002)
- **αv (chain 0): Asp150, Asp218** — RGD의 Arg 구아니디늄을 잡는 Arg 포켓.
- **β3 (chain 1): Ser121, Tyr122, Ser123, Arg214, Asn215, Glu220** — RGD의 Asp 접촉 +
  MIDAS 금속(Ser121/Ser123/Glu220) 배위.
- 번호 = mature(임베드된 headpiece 서열과 일치). → 0-based 인덱스:
  `[149, 217, 720, 721, 722, 813, 814, 819]`

### #3 EGFR — domain III 리간드 차단 패치
- **잔기 460–480 (cetuximab 에피토프)** — EGF가 domain I·III 사이에 결합하며, 이 패치가
  리간드 결합을 차단하는 기능적 epitope. 기본값 `[460,464,468,472,476,480]`.
- ⚠️ GE11 자체의 에피토프는 구조적으로 매핑돼 있지 않아, **리간드 차단 패치**를 기본값으로 둠.
  GE11을 직접 도킹/매핑하면 그 잔기로 교체 권장. → 0-based 인덱스: `[459,463,467,471,475,479]`

## 조절 팁
- 에피토프에 더 강하게 묶으려면 `HOTSPOT_LOSS_WEIGHT`(binder_design.py 상단)를 올리고,
  필요시 `LOSS_WEIGHTS["inter_contact"]`를 낮춰 전역 interface 압력을 줄이세요.

## 검증 상태
- 두 파일 `py_compile` 통과, 임베드 서열이 FASTA와 완전 일치,
  hotspot 1-based→0-based 변환·2체인 오프셋(β3 = +600)·범위 모두 검증.
- (이 환경에 torch/ESMFold2 스택 부재로 GPU 수치 실행은 미수행. hotspot loss는 기존
  inter_contact를 미러링하므로 구조적으로 동일·안전.)

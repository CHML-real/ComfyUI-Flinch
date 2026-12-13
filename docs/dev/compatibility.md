# 호환성 조사: ComfyUI 코어와 협응 노드의 수학·커널

개발용 내부 문서. 조사 기준 커밋:

| 저장소 | 커밋 | 날짜 |
|---|---|---|
| comfyanonymous/ComfyUI | 6fe8a34 | 2026-12-12 |
| Zehong-Ma/ComfyUI-MagCache | 47bdd2a | 2025-11-27 |
| welltop-cn/ComfyUI-TeaCache | 91dff8e | 2025-07-12 |
| city96/ComfyUI-GGUF | 6ea2651 | 2026-01-12 |
| kijai/ComfyUI-KJNodes | 2a64f59 | 2026-12-10 |
| kijai/ComfyUI-WanVideoWrapper | a7439db | 2026-11-13 |
| ltdrdata/ComfyUI-Impact-Pack | b566dde | 2026-12-12 |
| lquesada/ComfyUI-Inpaint-CropAndStitch | 6005efc | 2026-10-21 |

코드 위치는 위 커밋 기준 `파일:줄`. 상위 저장소가 바뀌면 다시 확인한다.

---

## 1. 코어 수학 규약 (flowdiv가 가정하는 것과 실제)

### 1.1 flow 모델의 노이즈 제거 예측

`comfy/model_sampling.py:86` `CONST`

- 입력: `x_σ = σ · s · ε + (1 − σ) · x0`, `s = noise_scale` (기본 1.0)
- 노이즈 제거: `x̂0 = x − σ · v` (`calculate_denoised`)
- 종료: `inverse_noise_scaling` = `latent / (1 − σ)`

flowdiv 가정(`x_σ = (1−σ)x0 + σε`)은 `s = 1`일 때만 정확하다.

- `noise_scale ≠ 1`인 모델: HiDream-O1 (`supported_models.py:1779`, `s = 8`).
  trace·민감도는 그대로 유효(J = ∂x̂0/∂x는 정의상 같음). Tweedie 계수는 `σ²s²/(1−σ)`로 바뀐다 → 대상 모델 목록에 넣을 때 gating에서 사후 분산을 끄거나 계수를 고친다.
- 대상 영상 모델(Wan, LTX, Hunyuan, Z-Image)은 모두 `CONST` + `s = 1`.

### 1.2 σ ↔ timestep, shift

`ModelSamplingDiscreteFlow` (`model_sampling.py:294`): `σ = time_snr_shift(shift, t)`, `timestep = σ · 1000`.
flowdiv는 σ를 그대로 모델에 넘기므로 shift와 무관하다. 프로파일러가 만드는 SIGMAS는 이 σ 공간에서 정의한다.

### 1.3 SAMPLER가 받는 모델 = 인페인트 래퍼

`samplers.py:641` `KSamplerX0Inpaint`, `samplers.py:996`

SAMPLER의 `sampler_function`은 `model_k = KSamplerX0Inpaint(model_wrap)`를 받는다. `denoise_mask`가 있으면

```
x_in = x · m + latent · (1 − m)
out  = model(x_in) · m + latent · (1 − m)
```

이므로 측정되는 야코비안은 `M J M` (M = diag(m)). 결과:

- 마스크 밖은 J = 0. trace는 마스크 안만 더한 값인데 flowdiv의 `div = (Tr J − D)/σ`는 D를 전체 크기로 쓴다 → **D_eff = Σm 으로 바꿔야 한다.**
- `denoise_mask_function`(Differential Diffusion, `nodes_differential_diffusion.py:39`)은 σ마다 이진 마스크를 새로 만든다 → D_eff(σ)가 스텝마다 달라진다. 마스크는 σ만의 함수(x와 무관)라 유한차분은 유효.
- **Wan 2.2 TI2V-5B I2V**: 첫 프레임이 `denoise_mask`로 고정된다(`model_base.py:2003` 프레임별 timestep). 첫 잠재 프레임의 민감도 0은 "안정"이 아니라 "측정 대상 아님". 프레임 점수에서 제외하고 표시한다.
- LTX(`model_base.py:1238`)도 같은 구조(토큰별 timestep = mask · t).

Flinch 규칙: `denoise_mask`를 기록하고, trace는 D_eff로 정규화하며, 지도에서 m = 0 영역은 NaN(측정 안 함)으로 낸다.

### 1.4 중첩 잠재(오디오·영상 묶음)

`samplers.py:1298`, `utils.py:1445`

`latent_image.is_nested`이면(LTX-2 AV 등) 샘플러는 `(B, 1, N)`로 펼친 묶음을 받는다. flowdiv의 `pool_map`은 4D/5D를 가정 → 그대로 넣으면 지도 계산이 깨진다. trace(합)는 계산되지만 오디오 성분이 섞인다.

Flinch 규칙: `latent_shapes`로 다시 나눠 스트림별 trace·지도를 따로 낸다. 오디오 스트림은 `ModelSamplingAV.audio_scale`(`model_sampling.py:338`)로 스케일이 다르므로 영상과 합산하지 않는다.

### 1.5 모델 호출 경로와 후킹 지점

```
SAMPLER.sampler_function(model_k, ...)        ← flowdiv instrument_sampler_function (여기)
  KSamplerX0Inpaint                           ← 인페인트 마스크
    CFGGuider.predict_noise                   ← WrappersMP.PREDICT_NOISE
      sampling_function: pre_cfg → cfg → post_cfg
        calc_cond_batch                       ← WrappersMP.CALC_COND_BATCH, context windows
          model_function_wrapper (슬롯 1개)    ← MagCache, TeaCache가 덮어씀
            apply_model                       ← WrappersMP.APPLY_MODEL
              diffusion_model                 ← WrappersMP.DIFFUSION_MODEL (EasyCache)
```

결정: **Flinch는 SAMPLER 래핑(가장 바깥)만 쓴다.**

- `model_function_wrapper`는 슬롯이 하나라 `set_model_unet_function_wrapper`를 쓰는 노드끼리 서로 덮어쓴다(MagCache `nodes.py:1221`). 여기 끼면 충돌.
- 바깥에서 재면 CFG·인페인트·context window까지 포함한 "샘플러가 실제로 쓰는 x̂0"의 야코비안이 나온다. 측정 대상으로 맞다.
- KSampler(MODEL 경로) 사용자용 노드는 내부에서 SAMPLER로 감싸 같은 경로를 쓴다.

---

## 2. 상태를 가진 패치: 프로브 호출이 오염시키는 것

flowdiv의 비침습 보장은 "모델이 같은 입력에 같은 출력을 내고, 호출 사이에 상태가 없다"는 전제 위에 있다. 아래 노드들은 이 전제를 깬다. **프로브 호출(같은 σ, x + hε)이 캐시 상태를 갱신하거나 캐시된 값을 받는다.**

### 2.1 EasyCache / LazyCache (코어, `comfy_extras/nodes_easycache.py`)

- `DIFFUSION_MODEL` 래퍼. 호출마다 `x_prev_subsampled`, `output_prev_norm`, `relative_transformation_rate`, `cumulative_change_rate`를 갱신(`:57–98`).
- 프로브 입력 변화 `|hε|`는 아주 작다 → `approx_output_change_rate`가 작아 **건너뛰기로 판정**(`:61`) → 출력 = `x + cache_diff`.
  - DIFFUSION_MODEL 출력이 v라면 `v = x + c` → `x̂0 = x − σ(x + c)` → `J = (1 − σ)I` → trace = (1 − σ)·D. **조용히 틀린 값.**
- 건너뛰지 않아도 상태가 갱신돼 **다음 실제 스텝의 건너뛰기 판정이 바뀐다** → 궤적이 달라진다.

### 2.2 MagCache (`ComfyUI-MagCache/nodes.py`)

- 스텝 번호는 σ로 찾는다(`:1179`, 상태 없음). 그러나 `magcache_state` / `accumulated_*`는 호출마다 누적(`:48–60`): 같은 스텝에서 프로브를 하면 `accumulated_ratio`가 다시 곱해진다.
- 건너뛴 호출은 `x += residual_cache` → 2.1과 같은 J ≈ (1 − σ)I.
- `transformer_options["enable_magcache"]`가 False면 계산은 다 하지만, 그 값은 `unet_wrapper_function`이 매 호출 덮어쓴다(`:1210`).

### 2.3 TeaCache (`ComfyUI-TeaCache/nodes.py`)

- modulated input(시간 임베딩 기반) 거리로 판정. 같은 σ의 프로브는 modulated input이 거의 같다 → **항상 건너뜀**.
- `enable_teacache = False`여도 `previous_modulated_input`은 먼저 갱신된다(`:106` → `:108`). 플래그로 끄는 것만으로는 상태 오염을 못 막는다.

### 2.4 APG (코어, `comfy_extras/nodes_apg.py`)

- `momentum ≠ 0`이면 `pre_cfg_function` 클로저의 `running_avg`가 호출마다 갱신(`:58–79`). 프로브가 가이던스 모멘텀을 바꿔 **궤적이 달라진다.** `momentum = 0`이면 상태 없음.

### 2.5 상태 없음(확인됨)

- Context windows (`comfy/context_windows.py:564`): 스텝을 σ 매칭으로 찾고, 같은 σ의 하위 호출은 스텝을 유지. 프로브 안전.
- Differential Diffusion: 마스크가 σ만의 함수. 안전(1.3의 D_eff 처리 필요).
- CFG, RescaleCFG, CFG-Zero류의 `sampler_cfg_function`: 호출 내부 계산만. 안전(측정값에 포함됨).
- k-diffusion SDE 계열의 BrownianTree 노이즈: 시드·σ로 결정, 전역 난수를 쓰지 않음. ancestral 계열의 전역 난수는 flowdiv가 프로브마다 재현·복원.
- 다단계 솔버(DPM++ 2M, SA-Solver 등)의 이전 출력 버퍼: 샘플러가 받는 값은 기준 호출 출력뿐이고 프로브 출력은 샘플러로 돌아가지 않는다. 안전.

### 2.6 Flinch 대응 (단계별)

v0.1 — **감지하고 거부**

1. 정적 감지(측정 전, 비용 0): `model_options`를 검사.
   - `transformer_options`의 `easycache`, `magcache_thresh`, `rel_l1_thresh` 키
   - `model_function_wrapper` 존재(MagCache·TeaCache·KJNodes 일부)
   - `sampler_pre_cfg_function`/`sampler_post_cfg_function` 클로저의 `__qualname__`·`__module__`(APG 등) — 허용 목록 밖이면 경고
2. 동적 감지(호환성 실행, 2.7): 측정 켬/끔 궤적 지문 비교.
3. 감지되면 측정을 하지 않고 노드가 이유를 출력. 샘플링은 그대로 진행.

v0.2 — **캐시 인지 측정**(선택)

- EasyCache: 프로브 호출에만 `DIFFUSION_MODEL` 래퍼에서 `easycache` 키를 뺀 `model_options`를 넘긴다(`model_k(x, σ, model_options=...)`로 전달 가능).
- MagCache/TeaCache: `model_function_wrapper`를 프로브 호출에서 빼고 `enable_* = False`, 그리고 `diffusion_model`의 캐시 속성(`magcache_state`, `teacache_state`, `accumulated_*`, `previous_*`, `cnt`)을 스냅숏→복원.
- 캐시가 켜진 상태에서는 샘플러의 기준 출력 f(x)가 캐시된 값일 수 있다 → **기준을 캐시 끈 상태로 한 번 더 계산**(+1 호출). 섞으면 차분이 `(f_nocache(x+hε) − f_cache(x))/h`가 되어 폭발한다.
- 어댑터별로 2.7의 동일성 검사를 통과해야 허용 목록에 올린다.

### 2.7 호환성 실행 (모든 새 조합의 필수 검사)

같은 워크플로·같은 시드로 두 번 실행:

| 실행 | 측정 | 기록 |
|---|---|---|
| A | 끔(계측만) | 호출별 출력 지문, 초기 노이즈 지문 |
| B | 켬 | 같은 항목 + 측정 호출의 출력 변형 검사, 재평가 차이 |

통과 조건: A와 B의 호출별 지문이 **모든 호출에서 비트 동일**, 재평가 차이 0.
하나라도 다르면 그 조합은 "비호환"으로 기록하고 노드에서 막는다. 결과는 `compat_matrix.json`(조합 → 통과/실패, 날짜, 커밋)으로 레포에 남긴다.

---

## 3. 커널·정밀도와 유한차분 간격 η

유한차분 `(f(x + hε) − f(x))/h`는 f가 매끄럽다고 가정한다. 양자화 커널은 f를 계단 함수로 만든다. 계단 폭보다 h가 작으면 차분은 반올림 점프만 본다.

| 경로 | 무엇이 양자화되나 | 상대 해상도(대략) | 영향 |
|---|---|---|---|
| bf16 연산 | 활성 | 2⁻⁸ ≈ 0.4% | flowdiv 실측: trace 안정, 제곱 민감도는 잡음 지배 → 교차 추정 기본값 |
| fp16 연산 | 활성 | 2⁻¹¹ ≈ 0.05% | Wan 5B 실측: trace 안정 |
| GGUF (Q4–Q8) | **가중치만**, 연산은 역양자화 후 fp16/bf16 (`ComfyUI-GGUF/ops.py:156,177`) | 가중치 고정 → x에 대해 여전히 매끄러움 | bf16과 같은 취급. 상태 없음 |
| fp8 가중치(일반) | 가중치 | 〃 | bf16과 같은 취급 |
| **fp8 fast(`fp8_linear`)** | **활성까지 e4m3로 양자화** (`comfy/ops.py:944`, 스케일 1, ±448 클램프) | 2⁻³ = 12.5% | 블록 안 모든 선형층 입력이 계단화. η = 0.01은 계단보다 훨씬 작다 → **η 스윕 필수, 기본 금지 후보** |
| SageAttention (`ComfyUI-KJNodes/nodes/model_optimization_nodes.py:28`) | Q·K int8(블록별), PV fp16 또는 fp8 | int8 ≈ 0.8% / fp8 12.5% | `pv_fp8` 계열은 fp8 fast와 같은 취급. 결정성 미확인 → 2.7로 검사 |
| torch.compile | 없음(연산 융합) | — | 같은 모양이면 재컴파일 없음. 프로브는 같은 모양 |

Flinch 규칙:

- 커널 구성(가중치 dtype, fp8 fast 여부, attention 백엔드, GGUF 종류)을 측정 기록에 함께 남긴다.
- 새 커널 구성마다 η 스윕(0.01 / 0.03 / 0.1): trace가 η에 대해 SEM 범위 안에서 평평한 구간을 찾고, 없으면 그 구성에서는 측정을 막는다.
- 민감도 지도는 같은 η·같은 커널 구성끼리만 비교한다(flowdiv README 규칙의 확장).

---

## 4. 모델별 메모 (Flinch 관점)

- **Wan 2.2 A14B (MoE)**: 코어에서는 전문가 두 개를 KSamplerAdvanced 두 개(start/end step)로 나눠 쓴다. 측정·프로필은 전문가별로 따로. 전환 지점 권고는 두 전문가의 Tr J/D 곡선이 만나는 구간을 근거로 한다.
- **Wan 2.2 TI2V-5B**: I2V에서 첫 잠재 프레임 제외(1.3).
- **Lightning / lightx2v 등 증류 LoRA**: CFG 1, 4스텝. 사후 분산 금지(flowdiv gating). 스텝이 4개뿐이라 매 렌더 측정은 렌더 비용 대비 너무 비싸다 → 프로필 모드만 권장.
- **LTX-2.x**: 중첩 잠재(1.4), 증류 스케줄은 정확히 8 σ(새 σ 금지 규칙과 충돌 없음: 프로파일러는 이 모델에서 SIGMAS를 바꾸지 않고 측정만).
- **HunyuanVideo 1.5**: 코어 구현에는 SSTA·top-k 같은 입력 의존 이산 연산이 없다(`comfy/ldm/hunyuan_video` 검색 결과). 코어 경로는 dense attention → 유한차분 안전. 래퍼 구현은 별도 확인.
- **Z-Image (lumina)**: flowdiv 실측 완료(bf16).

---

## 5. 지원 범위 밖

- **WanVideoWrapper**: 자체 로더·샘플러(`nodes_sampler.py`)·캐시(`cache_methods/`)·context window를 쓴다. 코어 SAMPLER/MODEL 경로를 타지 않아 Flinch가 후킹할 수 없다. 사용자가 많으므로 v0.3 이후 별도 어댑터 후보.
- 모델 내부(어텐션, 블록) 수정: 하지 않는다.

---

## 6. 출력이 다른 노드로 갈 때의 규약

- **MASK**: 코어 MASK는 `(B, H, W)` 픽셀 공간 float. 잠재 지도 `(T, H', W')` → 프레임 확장(`ModelSpec.frame_slices`) → VAE 공간 배율로 업샘플 → 프레임을 배치 축으로. 측정 안 한 영역(NaN)은 0으로 바꾸고 별도 "유효 영역" MASK를 함께 낸다.
- **SEGS (Impact Pack)**: `SEG(cropped_image, cropped_mask, confidence, crop_region, bbox, label, control_net_wrapper)` (`ComfyUI-Impact-Pack/modules/impact/core.py:52`). 픽셀 좌표 `crop_region` 안의 지도 평균을 `confidence`가 아니라 별도 점수로 계산해, 기준을 넘는 SEG만 남긴 SEGS를 출력한다(`confidence`는 검출기 값이라 덮어쓰지 않는다).
- **Crop & Stitch**: `InpaintCropImproved`의 MASK 입력으로 넘기면 마스크 주변만 잘라 생성 → DiT 연산량이 실제로 줄어드는 경로. 전체 프레임에 마스크만 걸면 연산량은 그대로다.
- **SIGMAS**: 코어 SIGMAS는 1D float 텐서, 마지막 0. 프로파일러 출력도 같은 형식.

# Density Guidance를 ComfyUI flow 모델로 옮기기

근거: Karczewski, Heinonen, Garg, *Devil is in the Details: Density Guidance for Detail-Aware
Generation with Flow Models*, ICML 2025 (arXiv 2502.05807). 참조 구현
`rafalkarczewski/diffusion-density` e0e48d5 `guidance.py` (JAX, λ = log SNR 매개화).

## 1. 기호

ComfyUI `CONST` (noise_scale = 1):

- `x_σ = α x0 + σ ε`, `α = 1 − σ`, `σ ∈ [0, 1]`
- 모델 출력 `x̂0 = D(x, σ)` (샘플러가 받는 denoised)
- 예측 노이즈 `ε̂ = (x − α x̂0)/σ`
- 점수 `s = ∇log p_σ(x) = (α x̂0 − x)/σ² = −ε̂/σ` → `‖σ s‖² = ‖ε̂‖²`
- 라플라시안 `Δlog p = div s = (α Tr J − D)/σ²`, `J = ∂x̂0/∂x` (flowdiv trace)

λ = log SNR = 2 log((1−σ)/σ). `dλ/dσ = −2/(σ(1−σ))`. 참조 코드의 `f(λ) = dlogα/dλ = σ/2`, `g2(λ) = σ²`.

σ 시간에서 PF-ODE는 `dx/dσ = f x − ½g² s`, `f = −1/(1−σ)`, `g² = 2σ/(1−σ)`.
이 식이 ComfyUI Euler의 `v = (x − x̂0)/σ`와 같다는 것을 확인함(`v = ε̂ − x̂0`).

## 2. 결정적 Density Guidance (논문 Eq. 23–24)

점수를 `η s`로 바꾼다.

```
η = 1 + Q / ‖ε̂‖²,   Q = √(2D) · Φ⁻¹(q)
```

추가 모델 호출 없음. PF-ODE가 점수에 대해 선형이고 `x̂0`가 점수의 아핀 함수이므로,
점수를 바꾸는 것은 샘플러에 넘기는 denoised를 다음으로 바꾸는 것과 같다.

```
x̂0' = x̂0 − σ(η − 1) ε̂ / α
```

이 형태는 η = 1이면 `x̂0`를 비트 그대로 돌려준다(q = 0.5에서 원래 샘플러와 동일).
어떤 ODE 솔버(euler, dpmpp_2m, …)에 넣어도 DG-ODE의 이산화가 된다.

방향: `q < 0.5` → `Φ⁻¹(q) < 0` → `η < 1` → 로그밀도 낮아짐 → 디테일 많아짐.
`q > 0.5`는 반대(매끈해짐).

적용 구간: 논문은 `[T, t*]`, t*는 log SNR = 1 → σ* = 1/(1 + e^{1/2}) ≈ 0.3775.
σ → 1에서 `1/α`가 발산하므로 σ_start(기본 0.97) 위에서는 적용하지 않는다. **논문과 다른 점.**

## 3. 확률적 Density Guidance (논문 Eq. 25–26, 참조 코드 `stochastic_density_guidance_sampler`)

참조 코드를 그대로 따른다.

```
η = 1 + (Q − σ² ν² Δlog p) / ‖σ s‖²
  = 1 + (Q − ν² (α Tr J − D)) / ‖ε̂‖²
drift: DG-ODE (위 η)
noise: ν · g · P z,  P = I − n nᵀ,  n = s/‖s‖
```

`ν`는 참조 코드의 `noise_strength`(g에 대한 상대값). λ 시간에서 잡음 분산 `ν² σ² Δλ` =
σ 시간에서 `ν² g² |Δσ|`임을 확인함(`Δλ = 2|Δσ|/(σ(1−σ))`). 그래서 σ 시간 Euler +
`ν √(2σ|Δσ|/(1−σ)) P z`로 구현한다. 잡음은 창 [σ_lo, σ_hi] 안에서만(논문의 early/late 창).

Tr J는 flowdiv `estimate(..., quantities=("trace",), num_probes=k, fx=x̂0)`로 구한다.
논문은 Rademacher 1개(k = 1). 스텝당 추가 호출 k개, 잡음 창 안에서만.

## 4. 영상 차원 문제와 `image_equivalent` 척도

`η − 1 ≈ Φ⁻¹(q) √(2/D)` (‖ε̂‖² ≈ D). 원소당 효과가 `1/√D`로 줄어든다.
EDM2 512 잠재는 D = 4·64·64 = 16384, Wan 5B 121프레임 720p 잠재는 수백만.
같은 q로는 영상에서 효과가 거의 사라진다.

`image_equivalent`: `Q = √2 · Φ⁻¹(q) · D / √D_ref`, D_ref = 16384.
→ `η − 1 ≈ Φ⁻¹(q) √(2/D_ref)`, 원소당 효과가 논문 이미지 실험과 같다.
이때 q는 더 이상 "최종 로그밀도의 분위수"가 아니다(분위수 단위로는 √(D/D_ref)배 더 극단).
`paper_exact`는 논문 정의 그대로(장난감 검증용, 저차원용).

`per_frame`: 잠재 프레임마다 η를 따로(프레임 차원 D_f = C·H·W). 프레임별 디테일 수준을 맞추려는
목적. 논문에 없는 확장 — 검증 대상.

## 5. 마스크

`extra_args["denoise_mask"]`가 있으면 ‖ε̂‖²와 D를 마스크 가중으로 계산하고 수정은 마스크 안에만.

## 6. 시작 노이즈 정규화 (선택)

참조 코드는 DG 전에 시작 노이즈 노름을 χ(D) 중앙값으로 맞춘다("일관된 결과"). σ_max ≥ 0.999일 때만
(txt2vid). 켜면 q = 0.5에서도 원래 샘플러와 결과가 달라지므로 기본은 끔.

## 7. 거부 조건

- `CONST`가 아니거나 noise_scale ≠ 1 → 거부.
- 확률적 버전: 상태를 가진 패치(compatibility.md §2) 감지 시 거부(프로브 호출이 있으므로).
  결정적 버전은 추가 호출이 없어 캐시와 함께 써도 된다.

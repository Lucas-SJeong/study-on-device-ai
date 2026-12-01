# Optimization — Quantization & Pruning

온디바이스 AI(On-Device AI) 환경에서 모델 크기와 추론 비용을 줄이기 위한 **양자화(Quantization)**와 **가지치기(Pruning)** 실습 노트북 및 핵심 개념 정리입니다.

## 구성 파일

| 파일 | 내용 | 상태 |
| :--- | :--- | :---: |
| [`quantization.ipynb`](./quantization.ipynb) | 대칭 균일 양자화 직접 구현 및 TFLite INT8 완전 정수 양자화 변환 | `Completed` |
| [`pruning.ipynb`](./pruning.ipynb) | 가중치 크기 기반 마스크(`make_masks`)를 이용한 가지치기 실습 | `In Progress` |

---

## 1. 기준 모델 (Baseline Fashion-MNIST CNN) & `BASE_WEIGHTS` 구조

* **데이터셋**: Fashion-MNIST (`(60000, 28, 28, 1)` 학습용, `(10000, 28, 28, 1)` 테스트용, `0~1` 정규화)
* **모델 구조**:
  `Input(28, 28, 1)` → `Conv2D(16, 3)` → `MaxPooling2D` → `Conv2D(32, 3)` → `MaxPooling2D` → `Flatten` → `Dense(128)` → `Dense(10)`
* **기준 성능**: 5 Epochs 학습 후 테스트 정확도 **`88.99%`** (`0.8899`)

### `BASE_WEIGHTS = base.get_weights()` 구조
학습 가능한 레이어 4개(`Conv2D` ×2, `Dense` ×2)마다 `[가중치(W), 편향(b)]` 한 쌍씩 총 **8개의 NumPy 배열**이 순서대로 저장됩니다.

```text
BASE_WEIGHTS = [W1, b1, W2, b2, W3, b3, W4, b4]
```

| 인덱스 | 레이어 | 종류 | Shape | 원소 개수 | 비중 |
| :-: | :--- | :---: | :--- | --: | --: |
| `[0]` | `Conv2D(16, 3)` | `W1` | `(3, 3, 1, 16)` (4D) | `144` | `0.07%` |
| `[1]` | `Conv2D(16, 3)` | `b1` | `(16,)` (1D) | `16` | `0.01%` |
| `[2]` | `Conv2D(32, 3)` | `W2` | `(3, 3, 16, 32)` (4D) | `4,608` | `2.23%` |
| `[3]` | `Conv2D(32, 3)` | `b2` | `(32,)` (1D) | `32` | `0.02%` |
| `[4]` | `Dense(128)` | `W3` | `(1568, 128)` (2D) | **`200,704`** | **`96.99%`** |
| `[5]` | `Dense(128)` | `b3` | `(128,)` (1D) | `128` | `0.06%` |
| `[6]` | `Dense(10)` | `W4` | `(128, 10)` (2D) | `1,280` | `0.62%` |
| `[7]` | `Dense(10)` | `b4` | `(10,)` (1D) | `10` | `0.005%` |

* **가중치(`N_WEIGHTS`)**: `206,736`개 (`99.91%`), **편향(`N_BIAS`)**: `186`개 (`0.09%`)
* **`is_weight(array)` (`array.ndim > 1`)**: 가중치(`2D`/`4D`)는 `True`, 편향(`1D`)은 `False`로 구분하여 경량화 대상만 선택적으로 처리합니다.

---

## 2. Quantization (양자화) — [`quantization.ipynb`](./quantization.ipynb)

$$\text{Model Size (Bytes)} = \frac{\text{Weights} \times \text{Bits}}{8}$$

32비트 실수(`float32`) 가중치를 8비트·4비트·3비트 등 낮은 정밀도의 정수 눈금으로 근사하여 모델 크기와 메모리 대역폭을 줄이는 기법입니다.

### ① 대칭 균일 양자화 (Symmetric Uniform Quantization)
```python
def quantize(w, bits):
    qmax = 2 ** (bits - 1) - 1
    max_val = np.max(np.abs(w))
    if max_val == 0:
        return np.zeros_like(w), 1.0
    scale = max_val / qmax
    q = np.clip(np.round(w / scale), -qmax, qmax)
    return q, scale
```
* **눈금 범위**: `[-qmax, +qmax]` (예: `3-bit` → `-3 ~ +3`, `8-bit` → `-127 ~ +127`)
* **스케일(`scale`)**: `np.max(np.abs(w)) / qmax`
  * 양수/음수 모두 대칭으로 수용하기 위해 `np.abs(w)` 기준 최댓값을 사용합니다.
  * 극단적인 이상치(Outlier)가 1개라도 섞이면 `scale`이 과도하게 커져 나머지 가중치가 전부 `0`으로 뭉개지는 현상이 발생할 수 있습니다.
  * 가지치기 등으로 배열이 모두 `0`일 때 `0`으로 나누는 것을 막기 위해 `max_val == 0` 방어 처리를 둡니다.
* **양자화 & 역양자화(시뮬레이션)**:
  * 양자화: $q = \text{clip}(\text{round}(w / \text{scale}), -q_{\max}, q_{\max})$
  * 역양자화: $\hat{w} = q \times \text{scale}$ (`float32`로 복원해 정확도 영향 확인)

### ② 왜 편향(Bias)은 양자화하지 않을까?
1. **압축 효율이 미미함**: 편향은 전체 파라미터의 **`0.09%`**(`186`개, `float32` 기준 약 `0.73 KB`)에 불과해 압축해도 전체 용량 감소가 거의 없습니다.
2. **정확도 민감도가 큼**: 편향 하나의 오차가 출력 뉴런 또는 Conv 채널 전체 픽셀의 활성화 기준(Threshold)을 일괄 이동시켜 정확도 하락 폭이 큽니다.
3. **하드웨어 추론 구조**: 실제 INT8 추론 엔진에서도 `int8 × int8` 누산 결과를 32비트(`int32`/`float32`) 누산기에 더한 뒤 마지막에 32비트 편향을 더하는 것이 표준입니다.

### ③ TFLite 완전 정수 양자화 (Full Integer INT8 Quantization)
시뮬레이션과 달리 가중치뿐만 아니라 **입력 · 중간 활성화값 · 출력까지 모두 실제 `int8` 정수**로 변환해 파일 크기를 물리적으로 축소합니다.

* **`representative_data()` (Calibration)**: 학습 데이터 300장(`x_train[i:i+1]`)을 제너레이터(`yield`)로 흘려보내 각 레이어 중간 활성화값의 동적 범위(최솟값~최댓값)와 눈금을 측정합니다.
* **`TFLiteConverter` 주요 옵션**:
  * `optimizations = [tf.lite.Optimize.DEFAULT]`
  * `representative_dataset = representative_data`
  * `target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]` (모든 연산을 INT8 전용으로 제한)
  * `inference_input_type = tf.int8`, `inference_output_type = tf.int8`
* **실제 측정 용량 비교** (`quantization.ipynb` 실행 결과):
  * `model_float.tflite` (`float32`): **`812 KB`**
  * `model_int8.tflite` (`int8`): **`212 KB`** (**약 3.8배 압축 / ~74% 용량 절감**)

---

## 3. Pruning (가지치기) — [`pruning.ipynb`](./pruning.ipynb) (`In Progress`)

절댓값이 작아 출력에 기여가 적은 가중치($\lvert w\rvert < \text{threshold}$)를 `0`으로 만들어 **희소성(Sparsity)**을 높이는 경량화 기법입니다.

* `make_masks(weights, ratio)`: 전체 가중치(`is_weight(w)`)의 절댓값 분포에서 하위 `ratio` 비율을 제거하기 위한 이진 마스크(`0`/`1`) 생성 진행 중

### Pruning vs. Quantization 비교

| 구분 | Pruning (가지치기) | Quantization (양자화) |
| :--- | :--- | :--- |
| **핵심 아이디어** | 중요도가 낮은 가중치를 `0`으로 제거 (**개수 축소 / 희소화**) | 각 숫자의 표현 비트 수 축소 (**정밀도 축소: `32-bit` → `8/4-bit`**) |
| **용량 절감 방식** | 희소 행렬 압축(Sparse format) 및 불필요한 연산 생략 | 가중치/활성화값 자체의 비트 폭(Bit-width) 축소 |

* **함께 적용 시**: 가중치 개수를 줄인 뒤(`Pruning`), 남은 값들의 비트 폭까지 줄여(`Quantization`) 온디바이스 환경에서 압축률과 연산 효율을 극대화할 수 있습니다.

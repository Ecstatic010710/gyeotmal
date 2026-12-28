# F5 Softmax 필터 — 재학습 없이 OCR 디코딩 단계에서 품질 병목 해결

[← README](../README.md) · [아키텍처](architecture.md) · [벤치마크](benchmarks.md)

`F5`는 OCR 인식기의 **원본(비재정규화) Softmax 출력**에서 ① 영문 알파벳 클래스를 배제하고 ② 확률 `0.65` 미만 토큰을 버리는 CTC 디코딩 규칙입니다. 모델 재학습·추가 연산 없이 한·영 혼용 간판 **`chrF++ 23.92 → 54.11 (+126%, 2.26배)`**, 순수 영문 간판 번역 스킵 **`100% (5/5, 0.0 ms)`**, `sample1`의 `17.48초` 디코더 반복 루프 해소를 달성했습니다.

- 구현: [`pipeline/jetson_nano/ctc.py`](../pipeline/jetson_nano/ctc.py) (`decode_tokens`, `F5_THRESHOLD`) ← [`ocr.py`](../pipeline/jetson_nano/ocr.py) `ctc_decode()`
- 검증 데이터: `K-STR-Bench` 120씬(한국어 100종 + 한·영 혼용 20종), 문자 토큰 `2,423`개 (Google Colab CPU-Only, Jetson Nano와 동일 모델·추론 조건)

---

## 1. 문제: P3450 실기기에서 드러난 3대 현장 병목

| # | 증상 | 사례 (`board6`) |
| :---: | :--- | :--- |
| ① | **자간 공백 오삽입** | `sample1` `'잔 디 보 호'` → `'잔디보 호'`(공백 Softmax `0.577`) → `'Grasshopper Lake'` 오역 |
| ② | **한·영 혼용 환각** | `sample5` `[HOT AMERICANO]` + `1000` → **`"How much is the US dollar worth?"`**, `sample3` 영문 슬로건 때문에 메인 한글 통누락 |
| ③ | **디코더 반복 루프** | `sample1` 배경 조형물 오인식(`'GIUF'`) + 다중 블록 `" ".join` → `"No-Dos"` **21회 반복** (`17,478.89 ms`, 번역 단독 `14,072.8 ms`) |

## 2. 가설 → 측정: K-STR 120씬 Softmax 분포

인식기 `korean_PP-OCRv5_mobile_rec`는 타임스텝마다 `11,947`개 문자 클래스의 Softmax 분포(합 `1.0`)를 출력합니다. 이 사전에는 한글 11,172자뿐 아니라 **영문 알파벳 52자(`A-Z, a-z`)**가 정식 클래스로 들어 있습니다.

| 세부 상황 | 토큰 수 | 평균 Softmax | 중앙값 | `P25` | `< 0.70` 비율 | 해석 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **정답 일치 한글** | 1,050 | **0.9559** | **0.9993** | **0.9937** | 5.33% | `0.65` 이상에서 정상 한글 대다수 보존 |
| **오인식/배경 한글** | 335 | **0.5570** | **0.4961** | 0.2363 | **62.69%** | `0.65` 미만 컷으로 노이즈 차단 |
| **실제 영문 간판** | 270 | **0.9170** | **0.9976** | **0.9795** | 10.37% | 사전에 영문 52자 포함 → **단순 임계값 불가** |
| 한글→영문 오인식 | 132 | 0.6941 | 0.8085 | 0.3904 | 41.67% | 조형물 영문 오검출(`GIUF`) |
| **정상 어절 공백** | 195 | **0.7714** | **0.7834** | 0.6009 | 35.38% | `0.65` 이상 유지 |
| **자간 오삽입 공백** | 21 | **0.6518** | **0.6242** | 0.5543 | **66.67%** | `0.65` 미만 제거로 `'잔디보 호'` 교정 |

![K-STR Softmax 분포와 F5 개선 대시보드](images/kstr_nano_softmax_spacing_dashboard.png)

## 3. F1 → F5: 가설별 결과

| 필터링 조건 | `K-STR 10` (`Primary`) | `K-STR 10` (`Multi-Ref`) | `K-STR 100` (`Multi-Box 56`) | `K-STR 100` (`Single-Box 44`) | **`K-STR 20` 혼용 (`Mixed`)** | 평균 번역 지연 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `F1` 기본 (`conf >= 0.5`) | 46.91 | 55.17 | 46.97 | 64.10 | 23.92 | 389.1 ms |
| `F2-Scene` 전체 공백 제거 | 31.02 | 43.35 | **29.71** (-17.26) | 59.65 | 19.19 | 333.1 ms |
| `F2-Block` 박스 내 공백 제거 | 42.63 | 51.75 | 47.95 | 64.48 | — | 373.9 ms |
| `F3` 자간 저신뢰 공백(`<0.65`) 제거 | 47.78 | 55.96 | 48.04 | 65.83 | — | 420.7 ms |
| `F4` Softmax 저신뢰만 제거 | — | — | — | — | 26.75 (+2.83) | — |
| **`F5` 제안 (영문 배제 + `0.65`)** | **48.71** | **56.96** | **51.79** | **71.06** | **54.11 (+30.19)** | **356.1 ms** |

*K-STR 10종은 수동 구축한 다중 참조 영어 정답 대비 `chrF++`, 100종과 20종 한·영 혼용은 한국어 정답 원문(Oracle Ko) 번역 결과 대비 `chrF++`입니다.*

- **`F2` (공백 일괄 제거)가 실패한 이유:** OPUS-MT의 SentencePiece(`source.spm`)는 공백을 단어 경계 기호(`\u2581`)로 학습했습니다. 공백을 지우면 서브워드가 과분할(평균 `7.7 → 9.9개`)되어 다중 박스 `chrF++`가 `46.97 → 29.71`로 폭락합니다(예: `'학교교문앞주차금지'` 입력 시 `95.55 → 28.92`).
- **`F4` (단순 Softmax 임계값)가 부족한 이유:** 실제 영문 간판 토큰도 평균 `0.917`(중앙값 `0.998`)로 높아 그대로 통과합니다. 영문 클래스를 따로 다뤄야 합니다.

## 4. 수학적 설계: 왜 비재정규화 Softmax인가

인식기의 타임스텝 출력은 $o_i = \dfrac{e^{z_i}}{\sum_j e^{z_j}}$ 입니다. 영문 클래스 집합을 $E$라 할 때 세 가지 선택지가 있습니다.

1. **로짓 `z_en = 0` 마스킹 — 불가.** $e^{0} = 1 \neq 0$ 이므로 음수 로짓을 가진 한글 클래스보다 오히려 커져 영문이 잔존합니다.
2. **로짓 `z_en = -∞` (= 영문 제거 후 재정규화) — 환각 유발.** 남은 한글 확률이 $o'_k = \dfrac{o_k}{1 - \sum_{e \in E} o_e}$ 로 부풀려집니다. `'MINI STOP'`의 `'O'`에서 한글 `'ㅇ'` 확률이 `0.005 → 0.50~0.95`로 급등해 영어 글자가 한글 오타로 바뀝니다.
3. **`F5`: 원본 $o$를 그대로 두고 임계값 `0.65` 적용.** $o_c \ge 0.65 > 0.5$ 이면 다른 모든 클래스는 $o_j \le 1 - o_c < 0.5 < o_c$ 이므로 $c$는 **수학적으로 유일한 1등**입니다. 따라서 arg-max 디코딩 결과를 바꾸지 않으면서, 영문 클래스는 확률 `~0.99`를 흡수하는 **거부 버퍼(Reject Buffer)**가 됩니다. 순수 영문 박스에서 한글 클래스에 남는 확률은 `0.000~0.038`뿐이라 자동 기각되고, `'Tall 사이즈'` 같은 혼합 박스는 영문 타임스텝만 탈락해 `'사이즈'`(`conf=0.921`)만 남습니다.

### 구현 (요약)

```python
# pipeline/jetson_nano/ctc.py
F5_THRESHOLD = struct.unpack("<f", struct.pack("<f", 0.65))[0]  # float32(0.65)

for index, score in zip(indices, scores):          # 타임스텝별 arg-max 클래스와 원본 Softmax 확률
    if index != 0 and index != previous:          # CTC: blank(0)와 연속 중복 제거
        char = characters[index]
        if ocr_filter == "baseline":
            text.append(char); kept.append(score)
        elif score >= F5_THRESHOLD:                # 재정규화 없이 원본 확률로 판단
            if char == " ":
                text.append(char)                  # 확신 있는 공백만 유지 (신뢰도 평균에서는 제외)
            elif not (char.isascii() and char.isalpha()):
                text.append(char); kept.append(score)   # 영문 알파벳은 배제
    previous = index
# F5: 공백 정규화 후 한글이 하나도 없으면 ("", 0.0) → 번역기를 호출하지 않음
```

블록 단위로는 `F5`일 때 박스 신뢰도 하한도 `0.5 → 0.65`로 올립니다(`OnnxOCR.run`). 한글이 없는 프레임은 `status: "no_text"`가 되어 번역 단계가 `0.0 ms`로 생략됩니다. 이 순수 파이썬 디코더는 NumPy 버전과 **무작위 입력 40,000건에서 동일한 출력**을 내도록 검증했고, [`tests/test_core.py`](../tests/test_core.py)에서 표준 라이브러리만으로 회귀 테스트합니다.

---

## 5. Before / After (P3450 Baseline → Orin Nano `FP16 + F5`)

| | Before — Jetson Nano P3450 (`CPU INT8`, `F1` 기본 필터) | After — Orin Nano Super (`CUDA FP16 + F5`) |
| :---: | :---: | :---: |
| **`sample1`** | <img src="images/hud_sample1_before_p3450.jpg" width="380" alt="P3450 sample1 HUD"> | <img src="images/hud_sample1_after_orin_f5.jpg" width="380" alt="Orin sample1 HUD"> |
| | `'GIUF'` 오인식 + `"No-Dos"` 21회 반복, **`TOTAL: 17479ms`** | `GIUF` 블록 기각, 반복 루프 해소 · 이 HUD 실행 `TOTAL: 856ms` (벤치마크 `740.21 ms`, `23.61배`). 단, `'위여'` 오탈자로 상투구 환각이 남아 **등급 C** → 차기 과제 `F5+` |
| **`sample5`** | <img src="images/hud_sample5_before_p3450.jpg" width="380" alt="P3450 sample5 HUD"> | <img src="images/hud_sample5_after_orin_f5.jpg" width="380" alt="Orin sample5 HUD"> |
| | `Tall`·`HOT AMERICANO`·`Dpmarket`이 섞여 **`"How much is the US dollar worth?"`** 환각 | 영문 토큰 배제 → `"How big is Americano?"`, `TOTAL: 637ms`. 초대형 `1,000원`은 미검출(`ocr_detection_miss`) |

**순수 영문 간판 스킵 (`A-Skip`)** — `kaist_100.jpg` (`BEAUTIPLEX`): 한글이 없어 블록 0개, `MT: 0ms`로 번역을 호출하지 않습니다. `kstr_all`의 순수 영문 5장(`TRENDICA`, `Technology`, `BEAUTIPLEX`, `MINI STOP` 2건) 모두 `100.0% (5/5)` 스킵되었습니다.

<p align="center"><img src="images/hud_kaist100_english_skip.jpg" width="480" alt="BEAUTIPLEX 순수 영문 간판 스킵 HUD"></p>

## 6. 한계와 다음 단계 (`F5+`)

87장 독립 GT 검증에서 비-A 오류 1위는 `ocr_recognition_error` **16건 (30.8%)**이었고, 그중 일부는 `F5`가 **한글과 같은 박스에 결합된 영문 고유명사**까지 지운 경우입니다(`new_sample_27`: `Mbed-OS와 Nucleo 보드를 이용한 실습` → `'-와 보드를'`).

- **`F5+` 개선안:** 고신뢰(`>= 0.65`) 한글이 일정 비율 이상 함께 있는 혼합 박스에서는 고신뢰 영문 토큰도 유지하고, **한글이 전혀 없는 순수 영문 박스만 통째로 기각**하도록 `ctc_decode` 조건을 정교화합니다.
- 나머지 과제(줄 단위 분리 배치 번역, 멀티스케일 폴백, Soft/Hard Timeout)는 [벤치마크 문서의 로드맵](benchmarks.md#6-차기-엔지니어링-로드맵)을 참고하세요.

---
title : Binary Response Models(2)-실습(LPM, Logit & Probit (이진 반응 모델))
date : 2026-11-04 21:17:10 +0900
categories : [Graduate School, (MGT6203) Data Analytics in Business_'25 Fall]
tags : [MGT6203, R 회귀분석, 이진반응모델, 로지스틱회귀, Logit, Probit, LPM]
math : true
---

## 1. R 코드 실습 — 한 줄씩 살펴보기

> 이번에는 **실습 코드가 무엇을 하는지** 위주로 설명하겠습니다.  
> 일부 숫자는 코드 안에 남아있던 계수값과 메모를 바탕으로 정리했습니다.

### 1.1 데이터 불러오기 및 전처리

```r
mydata = read.csv("Bank_customer_acquisition.csv")
str(mydata)
mydata$$Loan = as.factor(mydata$$Loan)   # 중요!
str(mydata)
```

- `read.csv()`: CSV 파일을 불러옵니다.
- `str()`: 각 변수가 어떤 타입(숫자형 `num`/`int`, 문자형 `chr`, 범주형 `Factor`)인지 확인합니다.
- `as.factor()`: `Loan`은 "Yes"/"No" 값을 가지는 **범주형 변수**이므로 factor로 바꿔줍니다.

**왜 factor 변환이 중요할까요?**  
factor로 바꾸면 R이 회귀분석 시 자동으로 **더미변수(dummy variable)** 를 만들어 줍니다. 알파벳 순서상 먼저 오는 "No"가 기준(baseline)이 되고, `LoanYes`라는 변수가 생깁니다.

| Loan | LoanYes (더미) |
|------|----------------|
| No | 0 |
| Yes | 1 |

> 남/녀, 찬성/반대 같은 범주를 숫자처럼 크기 비교하면 안 되기 때문에, "해당하면 1, 아니면 0"인 스위치로 바꿔주는 것이라고 생각하시면 됩니다.

### 1.2 LPM 추정

```r
lpm.res = lm(Acquisition ~ ., mydata)
summary(lpm.res)
head(sort(predict(lpm.res)))
tail(sort(predict(lpm.res)))
```

- `lm(Acquisition ~ ., mydata)`: 평소 쓰던 선형회귀 함수입니다. `~ .`은 "Acquisition을 제외한 **나머지 모든 변수**를 설명변수로 쓰겠다"는 뜻입니다. \(y\)가 0/1이니 이게 바로 LPM입니다.
- `predict(lpm.res)`: 각 고객의 예측값 \(\hat y\), 즉 **예측된 가입 확률**을 계산합니다.
- `sort()` 후 `head()` / `tail()`: 예측값을 크기순으로 정렬한 뒤 **가장 작은 6개 / 가장 큰 6개**를 봅니다.

**이걸 왜 볼까요?**  
바로 **LPM의 한계(확률이 0~1을 벗어나는 문제)** 를 확인하기 위해서입니다. `head`에서 음수가, `tail`에서 1보다 큰 값이 보인다면 "확률이 -5%, 110%"라는 말이 안 되는 예측이 나왔다는 뜻입니다.

### 1.3 Logit 모델 추정

```r
logit.res = glm(Acquisition ~ ., family = binomial(link = logit), data = mydata)
summary(logit.res)
```

- Logit/Probit은 비선형 모델이라 `lm()`(최소자승법)을 쓸 수 없고, **`glm()`(Generalized Linear Model, 일반화 선형모형)** 을 사용합니다. 내부적으로 MLE로 추정합니다.
- `family = binomial`: 종속변수가 **0/1 두 가지 값**이라는 의미입니다.
- `link = logit`: 어떤 S자 곡선을 쓸지 정합니다.
  - Logit 모델 → `link = logit`
  - Probit 모델 → `link = probit`

> 즉, Probit 모델을 돌리고 싶다면 아래처럼 **딱 한 단어만** 바꾸면 됩니다.
> ```r
> probit.res = glm(Acquisition ~ ., family = binomial(link = probit), data = mydata)
> ```

### 1.4 확률 예측 → 0/1 예측으로 바꾸기

```r
yhat = rep(1, nrow(mydata))                  # ① 일단 모두 1로 채운 벡터 생성
predict(logit.res, type = "response")        # ② 각 고객의 예측 확률 G(Xβ)
mean(mydata$Acquisition)                     # ③ threshold c = 실제 가입 비율
predict(logit.res, type = "response") < mean(mydata$Acquisition)   # ④ 기준보다 작은가? (TRUE/FALSE)

yhat[predict(logit.res, type = "response") < mean(mydata$Acquisition)] = 0   # ⑤ TRUE인 자리만 0으로
yhat
```

이 부분이 이번 코드에서 **가장 중요한 부분**이라 단계별로 보겠습니다.

**① `rep(1, nrow(mydata))`**  
고객 수(행 개수)만큼 1을 반복한 벡터를 만듭니다. "일단 모두 가입한다고 예측해 놓고, 아닌 사람만 0으로 고치자"는 전략입니다.

**② `predict(..., type = "response")`**  
`type = "response"`를 쓰면 \(G(X\beta)\), 즉 **0~1 사이의 확률**을 돌려줍니다.  
(이 옵션을 빼면 \(X\beta\) 값 자체가 나옵니다. 아래 partial effect 계산에서 이 차이를 활용합니다.)

**③ `mean(mydata$Acquisition)`**  
0/1 변수의 평균 = 1의 비율 = 실제 가입 비율 \(\bar y\)입니다. 이걸 threshold \(c\)로 사용합니다. (메모상 약 0.336)

**④ 비교 연산**  
각 고객의 예측 확률이 \(c\)보다 작은지 비교해서 `TRUE`/`FALSE` 벡터를 만듭니다.

**⑤ 논리 인덱싱(logical indexing)**  
`yhat[TRUE/FALSE 벡터] = 0`은 **TRUE인 위치만 골라서 0으로 바꾸라**는 뜻입니다.

> **비유:** 반 친구 30명에게 일단 모두 "합격" 스티커를 붙여놓고,  
> 예상 점수가 커트라인보다 낮은 친구들(TRUE)의 스티커만 "불합격"으로 바꿔 붙이는 것과 같습니다.

| 고객 | 예측 확률 | < 0.336 ? | yhat |
|------|-----------|-----------|------|
| 1 | 0.52 | FALSE | 1 |
| 2 | 0.18 | TRUE | **0** |
| 3 | 0.41 | FALSE | 1 |
| 4 | 0.09 | TRUE | **0** |

### 1.5 Confusion Matrix와 정확도 계산

```r
confusion = table(yhat, mydata$Acquisition)
confusion
sum(diag(confusion)) / sum(confusion)            # 전체 정확도 (PCP)
confusion[1,1] / sum(confusion[,1])              # 실제 0 중 맞춘 비율: TN/(TN+FP)
confusion[2,2] / sum(confusion[,2])              # 실제 1 중 맞춘 비율: TP/(TP+FN)
```

- `table(yhat, mydata$Acquisition)`: 행 = 예측값, 열 = 실제값인 2×2 표를 만듭니다.
- `diag(confusion)`: 대각선 원소(TN, TP) = **맞춘 것들**
- `sum(confusion[,1])`: 1열 전체 = 실제로 0인 사람 수
- `sum(confusion[,2])`: 2열 전체 = 실제로 1인 사람 수

수업 당시 메모로 남겨둔 숫자로 표를 채워보면 다음과 같습니다. (총 1,000명)

|  | 실제 0 (미가입) | 실제 1 (가입) |
|---|---|---|
| **예측 0** | TN = 464 | FN = 116 |
| **예측 1** | FP = 200 | TP = 220 |

- 전체 정확도: \((464 + 220) / 1000 = 68.4\%\)
- 실제 미가입자 중 맞춘 비율: \(464 / (464 + 200) \approx 69.9\%\)
- 실제 가입자 중 맞춘 비율: \(220 / (220 + 116) \approx 65.5\%\)

가입자가 전체의 33.6%로 상대적으로 **희귀한 결과**인데도, 양쪽 모두 65~70% 수준으로 비교적 고르게 맞추고 있다는 점이 포인트입니다. 이게 threshold를 0.5가 아닌 \(\bar y\)로 둔 효과이기도 합니다.

### 1.6 "평균적인 고객"의 가입 확률 계산하기

```r
coef(logit.res)            # 추정된 계수 β
colMeans(mydata[, 1:4])    # Age, Income, HomeVal, Dist2Bank의 평균
```

- `coef()`: 절편과 각 변수의 계수를 뽑아줍니다.
- `colMeans(mydata[, 1:4])`: 1~4번째 열(숫자형 변수)의 평균을 구합니다.

이제 **"평균 나이, 평균 소득, 평균 집값, 평균 거리이면서 기존 대출이 있는(Yes) 고객"** 의 가입 확률을 두 가지 방법으로 구해봅니다.

**방법 1: 공식에 직접 대입**

```r
exp(-2.474310 + 7.540167e-03*5.56570e+01 + 1.885287e-05*9.22310e+04 +
    1.163095e-06*3.10222e+05 + (-5.215652e-01)*1.64933e+00 + 2.394259e-02*1) /
(1 + exp(-2.474310 + 7.540167e-03*5.56570e+01 + 1.885287e-05*9.22310e+04 +
    1.163095e-06*3.10222e+05 + (-5.215652e-01)*1.64933e+00 + 2.394259e-02*1))
```

\(\dfrac{e^{X\beta}}{1 + e^{X\beta}}\) 공식에 계수와 평균값을 그대로 넣은 것입니다. 마지막 `LoanYes`는 더미변수이므로 "Yes"인 경우 \(x = 1\)을 넣습니다.

직접 계산해보면,

$$
X\beta \approx -2.4743 + 0.4197 + 1.7388 + 0.3608 - 0.8602 + 0.0239 \approx -0.791
$$

$$
P(y=1 \mid X) = \frac{e^{-0.791}}{1 + e^{-0.791}} \approx \frac{0.453}{1.453} \approx 0.312
$$

즉, 평균적인 고객(대출 보유)의 가입 확률은 **약 31%** 입니다.

**방법 2: `predict()` 함수 사용 (더 편하고 실수가 적음)**

```r
xvalues = data.frame(Age = 5.56570e+01, Income = 9.22310e+04, HomeVal = 3.10222e+05,
                     Dist2Bank = 1.64933e+00, Loan = 'Yes')
predict(logit.res, newdata = xvalues, type = "response")
```

- `data.frame()`으로 원하는 고객 정보를 만들고,
- `newdata =`에 넣으면 그 고객의 예측 확률을 바로 계산해 줍니다.
- 주의: 변수 이름이 원래 데이터와 **정확히 같아야** 하고, `Loan`은 더미 숫자(1)가 아니라 원래 값인 `'Yes'`로 넣어야 합니다.

두 방법의 결과는 같게 나옵니다.

### 1.7 LPM과 Logit 계수 비교

```r
coef.lpm = coef(lpm.res)
coef.logit = coef(logit.res)
cbind(coef.lpm, coef.logit)
```

- `cbind()`: 두 벡터를 **옆으로 나란히 붙여서** 비교하기 쉽게 만듭니다.

이렇게 놓고 보면 두 모델의 계수 크기가 꽤 다를 거예요. 하지만 앞에서 말씀드렸듯이 **계수끼리 직접 비교하는 건 의미가 없습니다.** LPM 계수는 "확률 변화량"이고, Logit 계수는 "Log-Odds 변화량"이라 **단위 자체가 다르기** 때문입니다. 그래서 다음 단계에서 **부분효과**로 바꿔서 비교합니다.

### 1.8 Partial Effect 계산 및 비교

```r
xvalues = data.frame(Age = 5.56570e+01, Income = 9.22310e+04, HomeVal = 3.10222e+05,
                     Dist2Bank = 1.64933e+00, Loan = 'Yes')
xb = predict(logit.res, newdata = xvalues)   # type 생략 → Xβ (선형 결합값)
xb

PE.logit = dlogis(xb) * coef(logit.res)[-1]
PE.logit

PE.lpm = coef(lpm.res)[-1]   # LPM은 계수 자체가 partial effect
cbind(PE.lpm, PE.logit)
```

**한 줄씩 보면:**

- `predict(logit.res, newdata = xvalues)`: 이번에는 `type = "response"`를 **뺐기 때문에** 확률 \(G(X\beta)\)가 아니라 **\(X\beta\) 값 자체**(약 -0.791)가 나옵니다.
- `dlogis(xb)`: 로지스틱 분포의 **PDF** \(g(X\beta)\)를 계산합니다.  
  - R에서 `d`로 시작하는 함수는 **density(PDF)**, `p`로 시작하는 함수는 **CDF**입니다.
  - 즉 `dlogis()`는 \(g(\cdot)\), `plogis()`는 \(G(\cdot)\)입니다. (Probit이라면 `dnorm()`, `pnorm()`을 씁니다.)
- `coef(logit.res)[-1]`: `[-1]`은 **첫 번째 원소(절편)를 빼라**는 뜻입니다. 절편은 변수가 아니니 부분효과가 없죠.
- 두 개를 곱하면 \(g(X\beta) \times \beta_j\) = **5개 변수 각각의 partial effect**가 한 번에 계산됩니다.

**숫자로 확인해보면:**  
Logit에서는 \(g(z) = G(z)(1 - G(z))\)라는 성질이 있어서,

$$
g(X\beta) \approx 0.312 \times (1 - 0.312) \approx 0.215
$$

| 변수 | Logit 계수 | × 0.215 = Partial Effect | 해석 |
|------|-----------|---------------------------|------|
| Age | 0.00754 | ≈ 0.0016 | 나이 1살 ↑ → 가입 확률 약 0.16%p ↑ |
| Income | 1.89e-05 | ≈ 4.05e-06 | 소득 10,000 ↑ → 가입 확률 약 4%p ↑ |
| HomeVal | 1.16e-06 | ≈ 2.5e-07 | 집값 100,000 ↑ → 가입 확률 약 2.5%p ↑ |
| Dist2Bank | -0.5216 | ≈ -0.112 | 거리 1단위 ↑ → 가입 확률 약 11%p ↓ |
| LoanYes | 0.0239 | ≈ 0.0051 | 대출 보유 고객이 가입 확률 약 0.51%p ↑ |

> **%와 %p는 다릅니다!**  
> 확률이 31%에서 31.5%로 올랐다면, "0.5%**p**(퍼센트포인트) 올랐다"고 해야 정확합니다.  
> "0.5% 올랐다"고 하면 31%의 0.5%, 즉 0.155%p 올랐다는 뜻으로 오해할 수 있어요.

> **더미변수 부분효과에 대한 작은 주의점**  
> `Loan`은 0 아니면 1이라 "조금씩 늘린다"는 미분 개념이 엄밀히는 맞지 않습니다.  
> 더 정확하게는 `Loan='Yes'`일 때 확률과 `Loan='No'`일 때 확률을 `predict()`로 각각 구해서 **차이**를 보는 방법도 있습니다.  
> 다만 효과가 작을 때는 위의 미분 방식 결과와 거의 비슷합니다.

**마지막으로 `cbind(PE.lpm, PE.logit)`** 으로 두 모델의 부분효과를 나란히 비교합니다. 이제는 **둘 다 "확률 변화량"이라는 같은 단위**이기 때문에 의미 있는 비교가 가능합니다.

- LPM의 부분효과는 **어떤 고객이든 똑같은 값**입니다.
- Logit의 부분효과는 **지금은 평균 고객 기준**으로 계산한 값이고, 다른 고객(예: 확률이 50% 근처인 고객)을 넣으면 값이 달라집니다.

---

## 2. 정리

### 2.1 언제 어떤 모델을 쓸까?

| 상황 | 추천 |
|------|------|
| 빠르게 대략적인 방향과 크기를 보고 싶다 | LPM |
| 확률 예측값이 반드시 0~1 안에 있어야 한다 | Logit / Probit |
| 극단적인 \(x\)값을 가진 관측치가 많다 | Logit / Probit |
| 결과를 Odds(몇 배)로 설명하고 싶다 | Logit |
| 오차가 정규분포라는 가정이 자연스럽다 | Probit |

### 2.2 R 코드 핵심 요약

| 목적 | 코드 |
|------|------|
| 범주형 변수 처리 | `as.factor()` |
| LPM | `lm(y ~ ., data)` |
| Logit | `glm(y ~ ., family = binomial(link = logit), data)` |
| Probit | `glm(y ~ ., family = binomial(link = probit), data)` |
| 예측 확률 \(G(X\beta)\) | `predict(model, type = "response")` |
| 선형결합값 \(X\beta\) | `predict(model)` |
| 로지스틱 PDF / CDF | `dlogis()` / `plogis()` |
| 정규분포 PDF / CDF | `dnorm()` / `pnorm()` |
| 혼동행렬 | `table(예측, 실제)` |

### 2.3 핵심 포인트

1. 종속변수가 **0/1 두 값**만 가지면 Binary Response Model을 사용합니다.
2. **LPM**은 0/1 변수의 기댓값이 곧 확률이라는 점을 이용한 선형회귀로, 쉽지만 **확률이 0~1을 벗어나고 효과가 항상 일정하다**는 한계가 있습니다.
3. **Logit/Probit**은 잠재변수와 CDF를 이용해 확률을 **S자 곡선**으로 표현하여, 항상 0~1 사이의 확률을 줍니다. 추정은 **MLE(`glm`)** 로 합니다.
4. Logit/Probit의 계수는 직접 해석이 어렵고, **Odds(\(e^{\beta_j}\)배)** 또는 **부분효과(\(g(X\beta)\cdot\beta_j\))** 로 해석합니다. 부분효과는 **\(x\)값에 따라 달라지며**, 확률이 50% 근처일 때 가장 큽니다.
5. 모델 평가 시 **전체 정확도뿐 아니라 각 결과별 정확도**도 확인해야 하며, 특히 **희귀한 결과를 잘 맞추는지**가 중요합니다.
# AI_EX_10
SECOM 데이터 기반 SVM 불량 탐지 성능 개선

# 개요
반도체 제조 공정에서는 다양한 센서 데이터를 활용하여 제품의 품질을 관리하고 불량 발생 여부를 예측한다. 그러나 실제 제조 데이터는 측정 변수의 수가 많고, 양품에 비해 불량품의 비율이 낮아 정확한 불량품 분류에 어려움이 있다.

본 연구에서는 반도체 제조 공정 데이터인 SECOM 데이터셋을 활용하여 양품과 불량품을 분류하는 SVM(Support Vector Machine) 모델을 구현하였다.

기존 연구에서 제시한 SVM 기반 분류 성능을 기준으로 하이퍼파라미터 최적화, Scaling 순서 변경, Feature Selection등 세 가지 실험을 수행하였다.

각 실험 결과를 기존 연구와 비교·분석하여 분류 성능 개선 가능성을 확인하고, 특히 불균형 데이터에서 중요한 평가 지표인 GM(Geometric Mean)을 중심으로 최적의 개선 방법을 도출하고자 한다.

# 문제 유형
■ 문제 유형
   ① 반도체 제조 공정 데이터에 기반한 이진 분류 문제
   ② 입력 : 반도체 제조 과정에서 측정된 센서 데이터
       출력 : 제품의 양품 또는 불량품 여부  
       
<img width="605" height="278" alt="image" src="https://github.com/user-attachments/assets/23b2e921-883c-41d0-91bb-e185080a8b05" />


■ 클래스 불균형 문제
   전체 1,568개 데이터 중 양품은 1,464개, 불량품은 104개로 
  구성, 불량품 비율 = 약 6.63%


■ 성능 평가 지표
   데이터에서는 모델이 대부분의 데이터를 양품으로 분류하더라도 높은 Accuracy를 얻을 수 있다.
하지만 실제 반도체 제조 현장에서는 불량품을 양품으로 판단하는 미 검출(False Negative)이 중요한 문제이므로 Accuracy만으로 모델의 성능을 평가하는 것은 적절하지 않다.
  따라서 양품과 불량품의 분류 성능을 동시에 고려할 수 있는 GM을 주요 평가 지표로 사용하였다.

<img width="953" height="318" alt="image" src="https://github.com/user-attachments/assets/4922acfa-bfc1-4fa3-894b-6d14ff4936c9" />


# 데이터 정의
■ SECOM 데이터 셋
   - UCI Machine Learning Repository에서 제공하는 SECOM(Semiconductor Manufacturing) 데이터셋.
   - SECOM 데이터셋은 실제 반도체 제조 공정에서 수집된 센서 측정값을 기반으로 제품의 양품과 불량품을 판별하기 
     위해 만들어진 데이터셋이다.
     (출처 : https://www.kaggle.com/datasets/paresh2047/uci-semcom)

   - 데이터는 구성
       Feature 데이터  : 반도체 제조 공정에서 수집된 센서 측정값
       Label 데이터     : 제품의 양품 및 불량품 여부

■ 데이터 전 처리
  ① 결측 값 처리
     기존 논문에서는 학습 데이터에서 결측 값이 300개를 초과하는 31개 Feature를 제거하고, 나머지 결측
     값은 각 Feature의 평균값으로 대체하였다.
  ② Feature Selection
     불필요하거나 분류에 기여도가 낮은 특성을 제거하여 데이터 차원을 축소한다.
     기존 논문에서는 Pearson 상관계수 절댓값이 0.1 이상인 12개 Feature를 선정하였다.
  ③ 클래스 불균형 처리
     - 양품과 불량품의 데이터 수 차이를 줄이기 위해 ADASYN(Adaptive Synthetic Sampling)을 적용.
       ADASYN은 소수 클래스 데이터 중 학습이 어려운 데이터 주변에 합성 데이터를 더 많이 생성하는 
       오버 샘플링 기법이다. 
  ④ Scaling
     - 센서별 측정 단위와 데이터 범위가 서로 다르므로 Scaling을 적용함.
     기존 논문에서 SVM에 가장 좋은 성능을 보인 Scaling 방법은 MaxAbs Scaling이다.


■ 기준 연구 모델
  - Park et al.(2024)의 논문 
       : Study on Data Preprocessing for Machine Learning Based on Semiconductor Manufacturing Processes
            (출처 : https://www.mdpi.com/1424-8220/24/17/5461?utm_source=chatgpt.com#Data_Availability_Statement)

  - 기존 연구에서는 6가지 머신러닝 모델, 5가지 오버샘플링 기법, 5가지 Scaling 방법을 조합하여 총 150가지 실험을 
  수행하여 SVM  기반의 최적의 조합을 선정 하였다.


# 모델 설계
<img width="559" height="494" alt="image" src="https://github.com/user-attachments/assets/14e71543-d1cc-4202-b38a-39346110affa" />

# 모델 평가
① Hyperparameter Optimization
    하이퍼 파라메터 최적화 수행

<img width="1288" height="426" alt="image" src="https://github.com/user-attachments/assets/3b08fcd9-6982-467d-bb38-99dcbd64d3d8" />

    ☞ ADASYN의 오버 샘플링 비율을 낮추고 SVM의 클래스 가중치를 적용한 것이 
       양품과 불량품의 분류 균형을 개선하는 데 효과적임.
    ☞ C와 Gamma의 조합을 변경하여 분류 경계를 최적화한 결과, GM 기준으로 
       기존 연구보다 높은 성능을 달성하였다. (1.91%p)

② Scaling 순서 변경
    - Scaling을 먼저 적용한 후 ADASYN을 수행
    - 실험의 목적은 데이터의 측정 범위를 먼저 정규화 하면 ADASYN이 합성 데이터를 생성하는 과정에서 더 적절한 
    이웃 관계를 형성할 수 있는지 확인하는 것.
<img width="933" height="299" alt="image" src="https://github.com/user-attachments/assets/1db8b39b-4dfc-4c4f-881d-22646bb595d7" />

   ☞ 제시된 논문의 결과와 비교했을 때 성능 지표가 동일하게 나타났다


③ Feature Selection Optimization ( Mutual Information )
   - 분류에 기여도가 낮은 Feature를 제거하고 주요 특성만으로 모델을 학습하도록 Feature Selection을 적용.
   - 목적 : SECOM 데이터셋은 측정 변수가 많고 데이터 수가 상대적으로 적기 때문에 고차원 데이터에 따른 과 적합 방지

    * 기존 논문에서는 Pearson 방식으로 상관계수 0.1 이상인 특징을 선택 (Feature 12개)
      현재는 Mutual Information(비선형 의존성 탐색)으로 Feature 20개 일 때 최적

<img width="1317" height="411" alt="image" src="https://github.com/user-attachments/assets/2b389f5e-29a5-42ca-95df-07fba2d6a102" />

  ☞ Feature Selection 과정에서 불량품 분류에 필요한 정보까지 제거되었거나, 선택된 Feature만으로 양품과 불량품의 
     분포를 충분히 구분하지 못함.

# 결과
기존 연구에서 제시한 SVM 기반 분류 결과를 기준으로 Hyperparameter Optimization, Scaling 순서 변경, Feature Selection의 세 가지 실험을 진행하였다.

개선 결과, Scaling 순서 변경은 기존 연구와 같은 성능을 보였으며, Feature Selection은 오히려 성능이 감소하였다. 
반면 하이퍼파라미터를 최적화한 결과, ADASYN의 sampling_strategy를 0.3으로 조정하고 SVM의 class_weight를 balanced로 설정하여 GM 0.7486을 달성하였다.

 이는 기존 연구의 GM 0.7295 보다 1.91%p 높은 결과이며, 본 연구에서 수행한 실험 중 가장 우수한 성능이다.
이번 연구를 통해 클래스 불균형 문제에서는 단순한 오버샘플링이나 Feature Selection보다 데이터의 특성에 맞는 오버샘플링 비율과 SVM의 클래스 가중치 및 하이퍼파라미터를 함께 최적화하는 것이 중요하다는 점을 확인하였다.
<img width="803" height="175" alt="image" src="https://github.com/user-attachments/assets/d6963441-05c5-4b18-bfd2-88ce3053bd49" />



# Stability-Aware RL: Preemptive Fall Prediction for Quadruped Robots (Lee & Jung, 2026, 대한기계학회 IT융합부문 학술대회)

> 과제 · 낸 날: 12/10 · 범위: 초록 전체 (1쪽) · 먼저 볼 곳: 영문 초록, 참고문헌 2편 · 연결: P1-M2·M3 (뒤집힘), P2 · 상태: 할 일
> - 1쪽 초록이라 결과 수치는 없다. "실험"에는 무엇을 비교하고 재겠다고 했는지 적는다
> - 같이 볼 것: 같은 초록집 139쪽 Lee & Jung, 2026. "Improving Reinforcement Learning Performance for Manipulator Picking Tasks via Asymmetric Actor-Critic with Privileged Information" (1쪽). 시뮬레이터에서만 아는 정보를 Critic에만 주는 구조로, P2-M1 특권 정책과 S3 PPO로 이어진다
> - (선택) 참고문헌 (2) Li, Krause, Hutter, 2025. "Robotic World Model: A Neural Network Simulator for Robust Policy Optimization in Robotics" (arxiv.org/abs/2501.10100) 1회차 30분. 세계 모델, P2-M5
> - 읽으며 생각할 것: ① P1에서 물리 값이 바뀌면 실패가 "느려짐"과 "뒤집힘"으로 갈렸다 (가벼운 몸에서 뒤집힘이 생기고, DR 정책은 질량·마찰 1.5배에서 뒤집힘 35%). 넘어짐 예측을 학습한 시뮬레이터와 마찰·질량이 다른 현실에서도 예측이 맞을까? ② 미래 t+1 ~ t+k를 예측한다. k를 늘리면 무엇이 좋아지고 무엇이 어려워질까? (S2에서 할인율 γ가 "얼마나 먼 미래를 보나"를 정한 것과 비교)

- 국문 제목: 안정성 인지 강화학습: 사족보행 로봇의 사전 넘어짐 예측 프레임워크
- 링크: https://ksme.or.kr/UploadData/Editor/Conference/202604/58F5012971E04097AFD65577A7900379.pdf#page=138 (초록집 138쪽, KSME26IT-Fr02A03)
- 읽은 날짜:

## 문제
이 논문이 풀려는 문제는? 왜 어려운가?

## 핵심 아이디어
한두 문장으로. 그림 하나로 설명한다면?

## 실험
어떤 환경·로봇에서, 무엇과 비교했고, 결과는?

## 한계
저자가 말한 한계 / 내가 본 한계

## 내 프로젝트와의 연결
Project 1·2에 가져올 수 있는 것, 따라 해볼 실험

## 아직 모르는 것
(질문 형태로)

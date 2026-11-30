# 스트리밍 알고리즘 4종 구현 및 정확도·메모리 트레이드오프 분석

Bloom Filter, Count-Min Sketch, HyperLogLog, Reservoir Sampling을 직접 구현하고
Brown Corpus(약 100만 토큰)를 한 토큰씩 스트림으로 처리하며 정확도, 메모리, 처리 시간을 비교한 과제입니다.

## 구성
- streaming_algorithms.py : 구현, 실험 코드 (데이터는 실행 시 자동 다운로드)
- results_stream/ : 실험 결과 CSV
- figures_stream/ : 파라미터 비교 그림
- requirements.txt : 필요한 라이브러리

## 실행 방법
pip install -r requirements.txt
python streaming_algorithms.py

실행에는 수 분이 걸립니다. 시간 측정값은 환경마다 다르지만 정확도 수치는 시드와 해시가 고정이라 같습니다.

이 프로젝트의 코드와 보고서 초안은 생성형 AI(Anthropic Claude)의 도움을 받아 작성했습니다.

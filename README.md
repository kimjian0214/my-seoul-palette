# My Seoul Color Palette Maker

수정 반영 사항:
- 결과 카드 오버레이 좌표를 1080x1350 고정 좌표로 수정해 사진/팔레트 위치 밀림 개선
- 결과 화면은 카드 중심으로 단순화: 카드 + 다운로드 + 공유 버튼
- 웹사이트 메인에 Red / Yellow / Green / Blue 컬러 팔레트 감성 요소 추가
- Tip 문구 제거
- 결과 카드 팔레트는 최종 분류된 색 계열을 중심으로 추출되도록 개선
  - Red Seoul: 빨강/핑크/자주 계열 우선
  - Yellow Seoul: 노랑/골드/황토/갈색 계열 우선
  - Green Seoul: 초록 계열 우선
  - Blue Seoul: 파랑/하늘/청록 계열 우선

## 실행 방법

```bash
py -m streamlit run app.py
```

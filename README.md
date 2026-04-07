# Patient–Doctor Simulation Playground
DSAIL@SKKU

## 구조

```
playground/
├── app.py              # Flask 서버
├── requirements.txt
└── templates/
    └── index.html      # 웹 UI
```

## 실행 방법

### 1. 의존성 설치
```bash
pip install -r requirements.txt
```

### 2. 서버 실행
```bash
python app.py
```

### 3. 브라우저 접속
```
http://localhost:5000
```

## 참고

- 최초 실행 시 Qwen/Qwen3-8B 모델이 자동으로 백그라운드에서 로딩됩니다.
- 모델 로딩 중에는 상단 상태 바가 표시되며, 완료 후 시작 버튼이 활성화됩니다.
- GPU(CUDA)가 있으면 float16으로, 없으면 CPU에서 float32로 실행됩니다.
- 10턴 후 Doctor LLM이 감별진단 + 최종 진단을 출력하고 종료됩니다.

## 프롬프트 수정

`app.py` 상단의 `PATIENT_SYSTEM` / `DOCTOR_SYSTEM` 변수를 수정하면
증상 프로필과 의사 지침을 바꿀 수 있습니다.

from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline

app = FastAPI()

# 1. Hugging Face의 다국어 Zero-Shot 분류 모델 로드
# (처음 실행 시 모델을 다운로드하느라 시간이 좀 걸립니다)
classifier = pipeline("zero-shot-classification", model="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli")

# 2. 우리가 분류하고 싶은 감정 라벨 정의 (Spring의 Enum과 매칭될 한국어)
candidate_labels = ["즐거움", "설렘", "뿌듯함", "차분함", "짜증", "분노", "슬픔", "피곤함"]
# 3. 요청 데이터 구조 정의
class AnalyzeRequest(BaseModel):
    content: str

# 4. 감정 매핑 (한국어 결과 -> Spring Enum 이름)
emotion_map = {
    "즐거움": "JOY",
    "설렘": "EXCITEMENT",
    "뿌듯함": "PROUD",
    "차분함": "CALM",
    "스트레스": "STRESS",
    "분노": "ANGER",
    "슬픔": "SADNESS",
    "피곤함": "TIRED"
}

@app.post("/analyze")
def analyze_emotion(request: AnalyzeRequest):
    # AI 모델 실행
    result = classifier(
        request.content, 
        candidate_labels, 
        hypothesis_template="이 문장의 감정은 {}이다."
    )
    
    # 가장 점수가 높은 라벨 가져오기
    top_label = result['labels'][0]
    top_score = result['scores'][0]
    
    # Spring Boot가 이해할 수 있는 영어 Enum 문자열로 변환
    mapped_emotion = emotion_map.get(top_label, "NORMAL")
    
    return {
        "emotion": mapped_emotion,
        "score": top_score,
        "korean_label": top_label
    }

# 실행: uvicorn main:app --reload --port 8000
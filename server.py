from fastapi import FastAPI, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import requests

app = FastAPI()

# Разрешаем доступ с любых сайтов (нужно для Loveable)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# HuggingFace API
API_URL = "https://api-inference.huggingface.co/models/Qwen/Qwen2-Audio-7B-Instruct"
API_TOKEN = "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"
headers = {"Authorization": f"Bearer {API_TOKEN}"}


@app.post("/transcribe")
async def transcribe(file: UploadFile):
    try:
        # Читаем аудио
        audio_bytes = await file.read()
        
        # Отправляем в Qwen Audio
        files = {"file": ("audio.wav", audio_bytes)}
        response = requests.post(API_URL, headers=headers, files=files)
        
        if response.status_code != 200:
            return {"error": f"Ошибка от модели: {response.status_code}"}
        
        result = response.json()
        
        # Берём распознанный текст
        text = result.get("text", "")
        
        return {"text": text}
    
    except Exception as e:
        return {"error": str(e)}

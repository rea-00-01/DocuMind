from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from documind.pipeline import ask

app = FastAPI(title="DocuMind V1", version="1.0.0")

class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)

@app.get("/health")
def health() -> dict:
    return {"status": "ok"}

@app.post("/ask")
def ask_endpoint(payload: Question) -> dict:
    try:
        return ask(payload.question)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

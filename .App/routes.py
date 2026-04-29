from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from services import buscar_resposta

router = APIRouter()

class perguntaRequest(BaseModel):
    pergunta:str

class respostaResponse(BaseModel):
    resposta:str

@router.post("/perguntas", response_model=respostaResponse)
async def perguntar (body: perguntaRequest):
    if not body.pergunta.strip():
        raise HTTPException(status_code=400, detail="Pergunta não pode ser vazia")
    resposta = await buscar_resposta(body.pergunta)
    
    if resposta is None:
        raise HTTPException(status_code=404, detail="Não encontrei informações suficientes na base")
    
    return respostaResponse(resposta=resposta)
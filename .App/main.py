from fastapi import FastAPI
from routes import router

app = FastAPI(title="RAG API")

app.include_router(router)
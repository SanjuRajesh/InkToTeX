from __future__ import annotations

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.routes import router

app = FastAPI(title="PageToTeX API", version="0.1.0")
app.include_router(router)
app.mount("/", StaticFiles(directory="app/static", html=True), name="static")

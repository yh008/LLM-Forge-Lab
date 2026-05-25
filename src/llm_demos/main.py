from __future__ import annotations

from contextlib import asynccontextmanager

import gradio as gr
from fastapi import FastAPI

from llm_demos.api.routes import initialize, router
from llm_demos.ui import create_ui


@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize()
    yield


app = FastAPI(title="LLM App Dev Demos", version="0.1.0", lifespan=lifespan)
app.include_router(router)
app = gr.mount_gradio_app(app, create_ui(), path="/")


import json
import logging

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

from backends import Backend, BedrockBackend, OpenAIBackend
from config import Settings, TargetConfig
from models import ChatCompletionRequest, AwsCredentials

logger = logging.getLogger(__name__)

app = FastAPI()

settings: Settings = None
backends: dict[str, Backend] = {}


def init_app(config: Settings):
    global settings, backends
    settings = config
    backends = {}
    
    for target in settings.targets:
        if target.proxy_type == "bedrock":
            backends[target.api_model_id] = BedrockBackend(target)
        elif target.proxy_type == "openai":
            backends[target.api_model_id] = OpenAIBackend(target)
    
    logger.info(f"Initialized {len(backends)} target(s): {list(backends.keys())}")


def get_backend(model_id: str) -> Backend:
    if model_id not in backends:
        raise HTTPException(status_code=400, detail=f"Model {model_id} not supported")
    return backends[model_id]


@app.post("/v1/credentials")
async def update_credentials(credentials: AwsCredentials, api_key: str):
    if api_key != settings.api_key:
        raise HTTPException(status_code=401, detail="Invalid API key")
    
    for backend in backends.values():
        if isinstance(backend, BedrockBackend):
            backend.update_credentials(credentials)
    
    logger.info(f"Updated AWS credentials, AccessKeyId={credentials.AccessKeyId[:8]}...")
    return {"status": "ok"}


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    auth_header = request.headers.get("Authorization", "")
    if auth_header.startswith("Bearer "):
        provided_key = auth_header[7:]
    else:
        provided_key = auth_header
    
    if provided_key != settings.api_key:
        raise HTTPException(status_code=401, detail="Invalid API key")
    
    raw_body = await request.json()
    logger.info(f"RAW REQUEST: {json.dumps(raw_body, indent=2)}")
    req = ChatCompletionRequest(**raw_body)
    
    backend = get_backend(req.model)
    
    try:
        result = await backend.chat_completion(req)
        
        if req.stream:
            return StreamingResponse(result, media_type="text/event-stream")
        else:
            return result
    
    except Exception as e:
        logger.error(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [backend.get_model_info() for backend in backends.values()],
    }

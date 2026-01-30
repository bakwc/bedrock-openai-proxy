import logging
from typing import Any, AsyncGenerator

from openai import AsyncOpenAI

from backends.base import Backend
from config import TargetConfig
from models import ChatCompletionRequest, ChatCompletionResponse, ChatCompletionChunk

logger = logging.getLogger(__name__)


class OpenAIBackend(Backend):
    def __init__(self, target: TargetConfig):
        self.target = target
        self.client = AsyncOpenAI(
            api_key=target.openai_api_key,
            base_url=target.openai_base_url,
        )
    
    async def chat_completion(
        self, 
        request: ChatCompletionRequest
    ) -> ChatCompletionResponse | AsyncGenerator[str, None]:
        logger.info(f"Forwarding request to OpenAI-compatible API: model={self.target.openai_model_id}, stream={request.stream}")
        
        kwargs = {
            "model": self.target.openai_model_id,
            "messages": [msg.model_dump(exclude_none=True) for msg in request.messages],
            "stream": request.stream,
        }
        
        if request.temperature is not None:
            kwargs["temperature"] = request.temperature
        if request.max_tokens is not None:
            kwargs["max_tokens"] = request.max_tokens
        if request.tools is not None:
            kwargs["tools"] = [tool.model_dump(exclude_none=True) for tool in request.tools]
        if request.tool_choice is not None:
            kwargs["tool_choice"] = request.tool_choice
        
        if request.stream:
            return self._stream_response(kwargs)
        else:
            response = await self.client.chat.completions.create(**kwargs)
            return ChatCompletionResponse(
                id=response.id,
                object=response.object,
                created=response.created,
                model=self.target.api_model_id,
                choices=[choice.model_dump() for choice in response.choices],
                usage=response.usage.model_dump() if response.usage else {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            )
    
    async def _stream_response(self, kwargs: dict[str, Any]) -> AsyncGenerator[str, None]:
        stream = await self.client.chat.completions.create(**kwargs)
        async for chunk in stream:
            chunk_data = ChatCompletionChunk(
                id=chunk.id,
                object=chunk.object,
                created=chunk.created,
                model=self.target.api_model_id,
                choices=[choice.model_dump() for choice in chunk.choices],
            )
            yield f"data: {chunk_data.model_dump_json()}\n\n"
        yield "data: [DONE]\n\n"
    
    def get_model_info(self) -> dict[str, Any]:
        return {
            "id": self.target.api_model_id,
            "object": "model",
            "created": 1234567890,
            "owned_by": "openai",
        }

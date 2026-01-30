from abc import ABC, abstractmethod
from typing import AsyncGenerator, Any
from models import ChatCompletionRequest, ChatCompletionResponse, ChatCompletionChunk


class Backend(ABC):
    @abstractmethod
    async def chat_completion(
        self, 
        request: ChatCompletionRequest
    ) -> ChatCompletionResponse | AsyncGenerator[str, None]:
        pass
    
    @abstractmethod
    def get_model_info(self) -> dict[str, Any]:
        pass

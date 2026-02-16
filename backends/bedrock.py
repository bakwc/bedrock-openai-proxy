import asyncio
import json
import logging
import os
import uuid
from typing import Any, AsyncGenerator

import boto3
from botocore.config import Config

from backends.base import Backend
from config import TargetConfig
from models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionChunk,
    Message,
    Tool,
    AwsCredentials,
)

logger = logging.getLogger(__name__)


def truncate(s: str, max_len: int = 200) -> str:
    if len(s) <= max_len:
        return s
    return s[:max_len] + f"... ({len(s)} chars)"


def map_finish_reason(bedrock_reason: str | None) -> str:
    mapping = {
        "end_turn": "stop",
        "tool_use": "tool_calls",
        "max_tokens": "length",
        "stop_sequence": "stop",
        "content_filtered": "content_filter",
    }
    return mapping.get(bedrock_reason, "stop") if bedrock_reason else "stop"


def convert_openai_content_to_bedrock(content: list[dict[str, Any]]) -> list[dict[str, Any]]:
    bedrock_content = []
    for block in content:
        if block.get("type") == "text":
            bedrock_content.append({"text": block.get("text", "")})
        elif "text" in block and "type" not in block:
            bedrock_content.append(block)
        else:
            bedrock_content.append(block)
    return bedrock_content


def convert_to_bedrock_messages(messages: list[Message]) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
    bedrock_messages = []
    system_messages = []
    pending_tool_results = []

    def flush_pending_tool_results():
        nonlocal pending_tool_results
        if pending_tool_results:
            bedrock_messages.append({"role": "user", "content": pending_tool_results})
            logger.debug(f"Flushed {len(pending_tool_results)} tool results as user message")
            pending_tool_results = []

    for i, msg in enumerate(messages):
        logger.debug(f"[{i}] Processing: role={msg.role}, has_tool_calls={bool(msg.tool_calls)}")
        if msg.role == "system":
            flush_pending_tool_results()
            if isinstance(msg.content, str):
                system_messages.append({"text": msg.content})
            else:
                system_messages.extend(convert_openai_content_to_bedrock(msg.content))
        elif msg.role == "tool":
            tool_result = {"toolResult": {}}
            if msg.tool_call_id:
                tool_result["toolResult"]["toolUseId"] = msg.tool_call_id

            content = msg.content
            if content is None:
                content = ""

            if isinstance(content, str):
                if content:
                    tool_result["toolResult"]["content"] = [{"text": content}]
                else:
                    tool_result["toolResult"]["content"] = [{"text": ""}]
            else:
                if content:
                    tool_result["toolResult"]["content"] = convert_openai_content_to_bedrock(content)
                else:
                    tool_result["toolResult"]["content"] = [{"text": ""}]

            logger.debug(f"[{i}] Tool result: {truncate(json.dumps(tool_result))}")
            pending_tool_results.append(tool_result)
        elif msg.role == "assistant" and msg.tool_calls:
            flush_pending_tool_results()
            content_blocks = []
            if msg.content:
                if isinstance(msg.content, str):
                    content_blocks.append({"text": msg.content})
                else:
                    content_blocks.extend(convert_openai_content_to_bedrock(msg.content))

            for tool_call in msg.tool_calls:
                function = tool_call.get("function", {})
                arguments_str = function.get("arguments", "{}")
                try:
                    arguments = json.loads(arguments_str)
                except json.JSONDecodeError:
                    arguments = {}

                content_blocks.append({
                    "toolUse": {
                        "toolUseId": tool_call.get("id", ""),
                        "name": function.get("name", ""),
                        "input": arguments
                    }
                })

            bedrock_msg = {"role": "assistant", "content": content_blocks}
            logger.debug(f"[{i}] Assistant with tool_calls converted")
            bedrock_messages.append(bedrock_msg)
        else:
            flush_pending_tool_results()
            if isinstance(msg.content, str):
                bedrock_msg = {"role": msg.role, "content": [{"text": msg.content}]}
            else:
                bedrock_msg = {"role": msg.role, "content": convert_openai_content_to_bedrock(msg.content)}
            logger.debug(f"[{i}] Regular message converted")
            bedrock_messages.append(bedrock_msg)

    flush_pending_tool_results()
    logger.debug(f"Final bedrock_messages count: {len(bedrock_messages)}")
    return bedrock_messages, system_messages if system_messages else None


def convert_to_bedrock_tool_config(tools: list[Tool] | None, tool_choice: dict[str, Any] | str | None) -> dict[str, Any] | None:
    if not tools:
        return None

    bedrock_tools = []
    for tool in tools:
        if tool.type == "function":
            bedrock_tools.append({
                "toolSpec": {
                    "name": tool.function.name,
                    "description": tool.function.description or "",
                    "inputSchema": {
                        "json": tool.function.parameters or {"type": "object", "properties": {}}
                    }
                }
            })

    bedrock_tool_choice = None
    if tool_choice:
        if isinstance(tool_choice, str):
            if tool_choice == "auto":
                bedrock_tool_choice = {"auto": {}}
            elif tool_choice == "none":
                bedrock_tool_choice = None
            elif tool_choice == "required":
                bedrock_tool_choice = {"any": {}}
        elif isinstance(tool_choice, dict):
            if "type" in tool_choice:
                if tool_choice["type"] == "function":
                    bedrock_tool_choice = {
                        "tool": {
                            "name": tool_choice["function"]["name"]
                        }
                    }
                elif tool_choice["type"] == "auto":
                    bedrock_tool_choice = {"auto": {}}
                elif tool_choice["type"] == "none":
                    bedrock_tool_choice = None
                elif tool_choice["type"] == "required":
                    bedrock_tool_choice = {"any": {}}

    if not bedrock_tool_choice:
        return {"tools": bedrock_tools}

    return {
        "tools": bedrock_tools,
        "toolChoice": bedrock_tool_choice
    }


def convert_to_openai_response(bedrock_response: dict[str, Any], model: str) -> ChatCompletionResponse:
    content = ""
    tool_calls = []

    if "output" in bedrock_response and "message" in bedrock_response["output"]:
        for content_block in bedrock_response["output"]["message"].get("content", []):
            if "text" in content_block:
                content += content_block["text"]
            elif "toolUse" in content_block:
                tool_use = content_block["toolUse"]
                tool_calls.append({
                    "id": tool_use.get("toolUseId", f"call_{tool_use.get('name', 'unknown')}"),
                    "type": "function",
                    "function": {
                        "name": tool_use.get("name", ""),
                        "arguments": json.dumps(tool_use.get("input", {}))
                    }
                })

    message: dict[str, Any] = {"role": "assistant", "content": content if content else None}
    if tool_calls:
        message["tool_calls"] = tool_calls

    usage = bedrock_response.get("usage", {})
    return ChatCompletionResponse(
        id=f"chatcmpl-{bedrock_response.get('id', 'unknown')}",
        object="chat.completion",
        created=bedrock_response.get("created", 0),
        model=model,
        choices=[
            {
                "index": 0,
                "message": message,
                "finish_reason": map_finish_reason(bedrock_response.get("stopReason")),
            }
        ],
        usage={
            "prompt_tokens": usage.get("inputTokens", 0),
            "completion_tokens": usage.get("outputTokens", 0),
            "total_tokens": usage.get("totalTokens", 0),
        },
    )


def convert_to_openai_chunk(bedrock_chunk: dict[str, Any], model: str, chunk_id: str) -> ChatCompletionChunk:
    delta_content = ""
    delta_tool_calls = None

    if "delta" in bedrock_chunk:
        for content_block in bedrock_chunk["delta"].get("content", []):
            if "text" in content_block:
                delta_content += content_block["text"]
            elif "toolUse" in content_block:
                tool_use = content_block["toolUse"]
                if not delta_tool_calls:
                    delta_tool_calls = []
                delta_tool_calls.append({
                    "index": len(delta_tool_calls),
                    "id": tool_use.get("toolUseId", f"call_{tool_use.get('name', 'unknown')}"),
                    "type": "function",
                    "function": {
                        "name": tool_use.get("name", ""),
                        "arguments": json.dumps(tool_use.get("input", {}))
                    }
                })
    elif "text" in bedrock_chunk:
        delta_content = bedrock_chunk["text"]

    delta: dict[str, Any] = {}
    if delta_content:
        delta["content"] = delta_content
    if delta_tool_calls:
        delta["tool_calls"] = delta_tool_calls

    return ChatCompletionChunk(
        id=chunk_id,
        object="chat.completion.chunk",
        created=bedrock_chunk.get("created", 0),
        model=model,
        choices=[
            {
                "index": 0,
                "delta": delta,
                "finish_reason": bedrock_chunk.get("stopReason") or None,
            }
        ],
    )


class BedrockBackend(Backend):
    def __init__(self, target: TargetConfig):
        self.target = target
        self.config = Config(read_timeout=300)
        self.bedrock_client = boto3.client("bedrock-runtime", region_name=target.region, config=self.config)
        self.bedrock_management_client = boto3.client("bedrock", region_name=target.region)
    
    def update_credentials(self, credentials: AwsCredentials):
        session_kwargs = {
            "aws_access_key_id": credentials.AccessKeyId,
            "aws_secret_access_key": credentials.SecretAccessKey,
            "region_name": self.target.region,
        }
        if credentials.SessionToken:
            session_kwargs["aws_session_token"] = credentials.SessionToken
        
        session = boto3.Session(**session_kwargs)
        self.bedrock_client = session.client("bedrock-runtime", config=self.config)
        self.bedrock_management_client = session.client("bedrock")
        
        logger.info(f"Updated AWS credentials for {self.target.api_model_id}, AccessKeyId={credentials.AccessKeyId[:8]}...")
    
    async def chat_completion(
        self, 
        request: ChatCompletionRequest
    ) -> ChatCompletionResponse | AsyncGenerator[str, None]:
        request_id = str(uuid.uuid4())[:8]
        logger.info(f"[{request_id}] Request: model={request.model}, stream={request.stream}, msg_count={len(request.messages)}, tools={len(request.tools) if request.tools else 0}")
        logger.debug(f"[{request_id}] Full request: {request.model_dump_json()}")

        bedrock_messages, system_messages = convert_to_bedrock_messages(request.messages)
        logger.debug(f"[{request_id}] Converted bedrock_messages: {json.dumps(bedrock_messages, default=str)}")
        logger.debug(f"[{request_id}] Converted system_messages: {json.dumps(system_messages, default=str)}")

        bedrock_kwargs: dict[str, Any] = {
            "modelId": self.target.bedrock_model_id,
            "messages": bedrock_messages,
        }
        if system_messages:
            bedrock_kwargs["system"] = system_messages
        if request.temperature is not None or request.max_tokens is not None:
            inference_config: dict[str, Any] = {}
            if request.temperature is not None:
                inference_config["temperature"] = request.temperature
            if request.max_tokens is not None:
                inference_config["maxTokens"] = request.max_tokens
            bedrock_kwargs["inferenceConfig"] = inference_config

        tool_config = convert_to_bedrock_tool_config(request.tools, request.tool_choice)
        if tool_config:
            bedrock_kwargs["toolConfig"] = tool_config
        logger.debug(f"[{request_id}] tool_config: {tool_config}")

        if request.stream:
            logger.info(f"[{request_id}] Sending streaming request to Bedrock")
            response = self.bedrock_client.converse_stream(**bedrock_kwargs)
            return self._stream_response(response, request_id)
        else:
            logger.info(f"[{request_id}] Sending non-streaming request to Bedrock")
            response = self.bedrock_client.converse(**bedrock_kwargs)
            logger.debug(f"[{request_id}] Bedrock response: {truncate(json.dumps(response, default=str))}")
            openai_response = convert_to_openai_response(response, self.target.bedrock_model_id)
            logger.debug(f"[{request_id}] OpenAI response: {truncate(openai_response.model_dump_json())}")
            return openai_response
    
    async def _stream_response(self, response: dict[str, Any], request_id: str) -> AsyncGenerator[str, None]:
        def stream_reader(queue: asyncio.Queue, loop: asyncio.AbstractEventLoop):
            for event in response["stream"]:
                loop.call_soon_threadsafe(queue.put_nowait, event)
            loop.call_soon_threadsafe(queue.put_nowait, None)

        chunk_id = f"chatcmpl-{os.urandom(12).hex()}"
        created = 0
        full_response = ""
        content_block_to_tool_index: dict[int, int] = {}
        next_tool_index = 0

        queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_event_loop()
        future = asyncio.get_event_loop().run_in_executor(None, stream_reader, queue, loop)

        while True:
            if future.done() and not future.cancelled():
                exc = future.exception()
                if exc:
                    logger.error(f"[{request_id}] Stream reader error: {exc}")
                    raise exc
            event = await queue.get()
            if event is None:
                break

            logger.debug(f"[{request_id}] Bedrock stream event: {json.dumps(event, default=str)}")
            if "messageStart" in event:
                created = event["messageStart"].get("created", 0)
                chunk = ChatCompletionChunk(
                    id=chunk_id,
                    object="chat.completion.chunk",
                    created=created,
                    model=self.target.bedrock_model_id,
                    choices=[{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                )
                logger.debug(f"[{request_id}] OpenAI chunk: {chunk.model_dump_json()}")
                yield f"data: {chunk.model_dump_json()}\n\n"

            elif "contentBlockStart" in event:
                content_block_index = event["contentBlockStart"]["contentBlockIndex"]
                start_info = event["contentBlockStart"]["start"]
                if "toolUse" in start_info:
                    tool_use = start_info["toolUse"]
                    tool_index = next_tool_index
                    next_tool_index += 1
                    content_block_to_tool_index[content_block_index] = tool_index
                    
                    chunk = ChatCompletionChunk(
                        id=chunk_id,
                        object="chat.completion.chunk",
                        created=created,
                        model=self.target.bedrock_model_id,
                        choices=[{
                            "index": 0,
                            "delta": {
                                "tool_calls": [{
                                    "index": tool_index,
                                    "id": tool_use.get("toolUseId", ""),
                                    "type": "function",
                                    "function": {
                                        "name": tool_use.get("name", ""),
                                        "arguments": ""
                                    }
                                }]
                            },
                            "finish_reason": None
                        }],
                    )
                    logger.debug(f"[{request_id}] OpenAI chunk: {chunk.model_dump_json()}")
                    yield f"data: {chunk.model_dump_json()}\n\n"

            elif "contentBlockDelta" in event:
                content_block_index = event["contentBlockDelta"]["contentBlockIndex"]
                delta = event["contentBlockDelta"]["delta"]
                
                if "text" in delta:
                    chunk = convert_to_openai_chunk(delta, self.target.bedrock_model_id, chunk_id)
                    delta_content = chunk.choices[0]["delta"].get("content", "")
                    if delta_content:
                        full_response += delta_content
                    logger.debug(f"[{request_id}] OpenAI chunk: {chunk.model_dump_json()}")
                    yield f"data: {chunk.model_dump_json()}\n\n"
                
                elif "toolUse" in delta and content_block_index in content_block_to_tool_index:
                    tool_index = content_block_to_tool_index[content_block_index]
                    input_chunk = delta["toolUse"].get("input", "")
                    
                    chunk = ChatCompletionChunk(
                        id=chunk_id,
                        object="chat.completion.chunk",
                        created=created,
                        model=self.target.bedrock_model_id,
                        choices=[{
                            "index": 0,
                            "delta": {
                                "tool_calls": [{
                                    "index": tool_index,
                                    "function": {
                                        "arguments": input_chunk
                                    }
                                }]
                            },
                            "finish_reason": None
                        }],
                    )
                    logger.debug(f"[{request_id}] OpenAI chunk: {chunk.model_dump_json()}")
                    yield f"data: {chunk.model_dump_json()}\n\n"

            elif "messageStop" in event:
                stop_reason = map_finish_reason(event["messageStop"].get("stopReason"))
                logger.info(f"[{request_id}] Streaming complete, finish_reason={stop_reason}")
                chunk = ChatCompletionChunk(
                    id=chunk_id,
                    object="chat.completion.chunk",
                    created=created,
                    model=self.target.bedrock_model_id,
                    choices=[{"index": 0, "delta": {}, "finish_reason": stop_reason}],
                )
                logger.debug(f"[{request_id}] OpenAI chunk: {chunk.model_dump_json()}")
                yield f"data: {chunk.model_dump_json()}\n\n"
                yield "data: [DONE]\n\n"
    
    def get_model_info(self) -> dict[str, Any]:
        return {
            "id": self.target.api_model_id,
            "object": "model",
            "created": 1234567890,
            "owned_by": "bedrock",
        }
    
    def list_inference_profiles(self):
        paginator = self.bedrock_management_client.get_paginator("list_inference_profiles")
        for page in paginator.paginate(typeEquals="APPLICATION"):
            for profile in page["inferenceProfileSummaries"]:
                name = profile.get("inferenceProfileName", "")
                arn = profile["inferenceProfileArn"]
                print(f"  {arn}   ({name})")

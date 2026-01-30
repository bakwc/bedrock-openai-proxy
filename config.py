import os
import yaml
from typing import Any, Literal
from pydantic import BaseModel, model_validator


class TargetConfig(BaseModel):
    api_model_id: str
    proxy_type: Literal["bedrock", "openai"]
    
    bedrock_model_id: str | None = None
    region: str | None = None
    
    openai_api_key: str | None = None
    openai_model_id: str | None = None
    openai_base_url: str | None = None
    
    @model_validator(mode="after")
    def validate_target_fields(self):
        if self.proxy_type == "bedrock":
            if not self.bedrock_model_id:
                raise ValueError("bedrock_model_id is required for bedrock proxy_type")
            if not self.region:
                self.region = "us-east-1"
        elif self.proxy_type == "openai":
            if not self.openai_api_key:
                raise ValueError("openai_api_key is required for openai proxy_type")
            if not self.openai_model_id:
                raise ValueError("openai_model_id is required for openai proxy_type")
            if not self.openai_base_url:
                self.openai_base_url = "https://api.openai.com/v1"
        return self


class Settings(BaseModel):
    api_key: str
    host: str = "0.0.0.0"
    port: int = 8000
    targets: list[TargetConfig]
    
    @model_validator(mode="after")
    def validate_unique_model_ids(self):
        model_ids = [t.api_model_id for t in self.targets]
        if len(model_ids) != len(set(model_ids)):
            raise ValueError("api_model_id must be unique across all targets")
        return self


ANTHROPIC_MODEL_PATTERNS = ["claude", "opus", "sonnet", "haiku", "anthropic"]


def load_settings(config_path: str | None = None) -> Settings:
    if config_path is None:
        config_path = os.path.join(os.path.dirname(__file__), "settings.yaml")
    with open(config_path) as f:
        data = yaml.safe_load(f)
    
    settings = Settings(**data)
    
    for target in settings.targets:
        api_model_id = target.api_model_id.lower()
        for pattern in ANTHROPIC_MODEL_PATTERNS:
            if pattern in api_model_id:
                raise ValueError(f"api_model_id cannot contain '{pattern}': {target.api_model_id}")
    
    return settings

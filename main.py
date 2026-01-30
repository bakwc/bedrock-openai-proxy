import argparse
import logging
import os

import uvicorn

from app import app, init_app
from config import load_settings
from backends import BedrockBackend

log_level = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(level=getattr(logging, log_level), format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def print_models(settings):
    for target in settings.targets:
        if target.proxy_type == "bedrock":
            backend = BedrockBackend(target)
            print(f"Available inference profiles for {target.api_model_id}:")
            backend.list_inference_profiles()


def run_server(host: str, port: int):
    uvicorn.run(app, host=host, port=port)


def main():
    parser = argparse.ArgumentParser(description="Bedrock OpenAI Proxy")
    parser.add_argument("--config", default=None, help="Path to config file")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("run", help="Start the webserver")
    subparsers.add_parser("list", help="List available models")

    args = parser.parse_args()

    settings = load_settings(args.config)

    if args.command == "run":
        init_app(settings)
        run_server(settings.host, settings.port)
    elif args.command == "list":
        print_models(settings)


if __name__ == "__main__":
    main()

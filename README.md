# Bedrock OpenAI Proxy

Proxy server to use AWS Bedrock models with OpenAI-compatible API. Works with Cursor IDE and other tools expecting OpenAI API.

Supports AWS SSO/token-based authentication.

## Setup

1. Clone the project

2. Install dependencies:
```bash
poetry install
```

3. Authorize in AWS:
```bash
aws sso login
```

4. Check available inference profiles:
```bash
poetry run python main.py list
```
First column is the model ID you need.

5. Copy `settings.yaml` and fill required fields:
```yaml
api_key: "my-secret-key"
host: "0.0.0.0"
port: 8000

targets:
  - api_model_id: "my-bedrock-model"
    proxy_type: bedrock
    bedrock_model_id: "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123"
    region: "us-east-1"
  
  - api_model_id: "gpt-4-proxy"
    proxy_type: openai
    openai_api_key: "sk-..."
    openai_model_id: "gpt-4"
    openai_base_url: "https://api.openai.com/v1"
```

Set `api_key` to any secret you want (for authentication). Each target gets its own `api_model_id` - avoid using anthropic names as it confuses Cursor. You can configure multiple targets with different backends (bedrock or openai-compatible APIs).

6. Run proxy:
```bash
poetry run python main.py --config my_settings.yaml run
```

7. Expose with ngrok:
```bash
ngrok http 8000
```

8. Configure Cursor IDE:
   - Set "Override OpenAI Base URL" to ngrok URL, e.g.: `https://123456789.ngrok-free.app/v1`
   - Set "OpenAI API Key" to your `api_key` from settings
   - Add your `api_model_id` to Cursor model list

9. Start using

## Token Refresh

If your AWS session expires, refresh credentials:
```bash
aws sso login
aws configure export-credentials | curl -X POST -H "Content-Type: application/json" -d @- https://YOUR_NGROK_URL.app/v1/credentials?api_key=YOUR_API_KEY
```

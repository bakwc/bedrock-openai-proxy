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
bedrock_model_id: "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123"
api_model_id: "my-model"
api_key: "my-secret-key"
```

`api_model_id` and `api_key` you should set yourself whatever you like, just avoid using anthropic names as it confuses Cursor and it switches to Anthropic API instead of OpenAI.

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

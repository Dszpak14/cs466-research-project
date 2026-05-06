import requests, json, os

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")

if not OPENROUTER_API_KEY:
    print("❌ ERROR: OPENROUTER_API_KEY environment variable not set!")
    print("Run: export OPENROUTER_API_KEY='your-key-here'")
    exit(1)

models = [
    "anthropic/claude-3.7-sonnet",
    "openai/gpt-4",
    "meta-llama/llama-3.3-70b-instruct",
]

for model in models:
    try:
        response = requests.post(
            url="https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                "Content-Type": "application/json"
            },
            data=json.dumps({
                "model": model,
                "messages": [{"role": "user", "content": "What is 2+2? Answer in one sentence."}]
            })
        )
        if response.status_code == 200:
            answer = response.json()['choices'][0]['message']['content']
            print(f"✅ {model}: {answer}")
        else:
            print(f"❌ {model} (status {response.status_code}): {response.text}")
    except Exception as e:
        print(f"❌ {model} exception: {e}")

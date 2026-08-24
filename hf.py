import config
from huggingface_hub import InferenceClient


def generate_response(
    prompt: str,
    temperature: float = 0.3,
    max_tokens: int = 1024
) -> str:

    key = getattr(config, "HF_API_KEY", None)

    if not key:
        return (
            "❌ Hugging Face API key is missing.\n\n"
            "Make sure HF_API_KEY is set in your .env file."
        )

    # Use a model that is currently routed through Hugging Face
    # Inference Providers.
    model = "openai/gpt-oss-120b:fastest"

    try:
        client = InferenceClient(
            provider="auto",
            api_key=key
        )

        response = client.chat_completion(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=temperature,
            max_tokens=max_tokens
        )

        content = response.choices[0].message.content

        if content and content.strip():
            return content.strip()

        return "❌ The AI returned an empty response."

    except Exception as e:
        return (
            "❌ Hugging Face request failed.\n\n"
            f"Error type: {type(e).__name__}\n"
            f"Error: {e}\n\n"
            f"Model: {model}"
        )
"""Smoke test: confirm the API key works and inspect a basic response."""

import anthropic
from dotenv import load_dotenv

load_dotenv()

MODEL = "claude-haiku-5-5"
client = anthropic.Anthropic()

response = client.messages.create(
    model = MODEL,
    max_tokens = 1024,
    messages = [
        {"role": "user", "content": "In one word, what color is the sky?"}],
)

for block in response.content:
    if block.type == "text":
        print("Reply:", block.text)


print("Stop Reason:", response.stop_reason)
print("Input Tokens:", response.usage.input_tokens)
print("Output Tokens:", response.usage.output_tokens)
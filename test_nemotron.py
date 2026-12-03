from openai import OpenAI
from decouple import config
client = OpenAI(
  base_url = "https://integrate.api.nvidia.com/v1",
  api_key = config("NEMOTRON_API_KEY")
)


completion = client.chat.completions.create(
  model=config("NEMOTRON_MODEL"),
  messages=[{"role":"user","content":"hello nemotron , can you tell me what i am doing and what project im try to integrate with you ?"}],
  temperature=1,
  top_p=0.95,
  max_tokens=16384,
  extra_body={"chat_template_kwargs":{"enable_thinking":True}},
  stream=True
)

for chunk in completion:
  if not chunk.choices:
    continue
  reasoning = getattr(chunk.choices[0].delta, "reasoning_content", None)
  if reasoning:
    print(reasoning, end="")
  if chunk.choices[0].delta.content is not None:
    print(chunk.choices[0].delta.content, end="")
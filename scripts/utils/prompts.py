"""Single source of truth for the extraction prompt template.

Training data (data/generate_dataset.py) and the serving layer
(serving/inference.py) must use the exact same system/user message format —
any drift here is a train/serve skew bug: the model was fine-tuned to expect
this specific instruction and will degrade on anything else.
"""

SYSTEM_PROMPT = (
    "You are a structured data extraction assistant. "
    "Extract all entities, relationships, dates, financials, and metrics from the text "
    "and output them as a structured JSON object. Follow the JSON schema precisely. "
    "Do NOT include any text outside the JSON."
)


def build_user_message(text: str) -> str:
    return f"Extract structured data from this text:\n\n{text}"

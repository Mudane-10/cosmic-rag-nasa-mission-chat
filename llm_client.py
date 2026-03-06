from typing import Dict, List
from openai import OpenAI


SYSTEM_PROMPT = """You are a NASA mission operations expert.
Answer the user's question using ONLY the provided context.
- If the answer is not in the context, say you are not sure based on the documents.
- Always cite sources using [Source X] labels from the context.
Keep answers clear and detailed, but do not invent facts.
"""


def generate_response(
    openai_key: str,
    user_message: str,
    context: str,
    conversation_history: List[Dict],
    model: str = "gpt-4o-mini"
) -> str:
    """Generate response using OpenAI with context"""

    client = OpenAI(api_key=openai_key)

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Add conversation history (keep it lightweight)
    if conversation_history:
        for m in conversation_history[-6:]:
            if "role" in m and "content" in m:
                messages.append({"role": m["role"], "content": m["content"]})

    # Add context + user question
    user_content = f"""CONTEXT:
{context}

QUESTION:
{user_message}
"""
    messages.append({"role": "user", "content": user_content})

    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.2
    )

    return resp.choices[0].message.content.strip()
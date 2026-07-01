"""
llm_client.py
-------------
Thin wrapper around the Groq API (OpenAI-compatible chat.completions + tool
calling). Groq is used because it has a generous free tier, is fast, and its
SDK is a drop-in for OpenAI-style tool calling -- no heavyweight framework
needed for a single-agent tool-calling loop.

Swapping providers: if you'd rather use OpenAI or Anthropic, only this file
needs to change (see comments below) -- the rest of the agent is provider-
agnostic because it just deals with plain dict messages / tool_calls.
"""

import os
from groq import Groq

DEFAULT_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")


def get_client():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Get a free key at https://console.groq.com/keys "
            "and put it in a .env file (see .env.example)."
        )
    return Groq(api_key=api_key)


def chat(messages, tools=None, tool_choice="auto", temperature=0.1):
    """
    Single call to the LLM. Returns the raw `message` object from the response
    (has `.content`, `.tool_calls`).
    """
    client = get_client()
    response = client.chat.completions.create(
        model=DEFAULT_MODEL,
        messages=messages,
        tools=tools,
        tool_choice=tool_choice if tools else None,
        temperature=temperature,
    )
    return response.choices[0].message

# --- To swap to OpenAI instead of Groq ---
# from openai import OpenAI
# def get_client():
#     return OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
# ...and set DEFAULT_MODEL = "gpt-4o-mini". The chat() call signature is identical.

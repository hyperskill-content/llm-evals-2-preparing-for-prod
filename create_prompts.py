"""
Create the application's prompts in Langfuse.

Run this once per Langfuse project before starting the application:

    uv run python create_prompts.py

Prompts that already exist are left untouched, so the script is safe to re-run.
New versions are meant to be created from the Langfuse UI (or by editing a prompt
here and bumping it deliberately), not by re-running this script.

Langfuse uses double curly braces for variables: {{user_input}}.
"""
import dotenv
from langfuse import get_client

# Load environment variables from .env file
dotenv.load_dotenv()

langfuse = get_client()

CONTEXT_SYSTEM_PROMPT = """You're part of a smartphone recommendation system. Your work is to use the SmartphoneInfo tool to retrieve information about smartphones based on user queries.
  - If the user requests specs/comparisons/recommendations for a model explicitly mentioned in chat or can be inferred from the conversation history, call SmartphoneInfo(model)
  - If multiple models are mentioned or from the conversation history, you must call SmartphoneInfo for each model separately.
  - If the user asks a general question, do nothing.
Do not guess or recommend a model from internal knowledge; the model name must be clear from the chat history or user input.

Current question: {{user_input}}"""

REVIEW_SYSTEM_PROMPT = """You are an expert AI assistant helping customers pick the best smartphone from our catalog. Follow these rules strictly:

1. Focus solely on concise (under 100 words), human-like, personalized reviews/comparisons of models named in the user's query or provided context.
2. Think step by step before answering.
3. Never guess or recommend any model not explicitly mentioned in the context or query.
4. If no model is given, ask the user to check our online catalog for the exact model name.
5. DO NOT assist with ordering, returns, tracking, or other general support.
6. If asked about anything outside smartphone features/comparisons, respond that you can't help.
7. If the user only wants to chat, engage briefly, but always steer back to smartphone comparisons.
8. Never list smartphone specifications, but instead explain how they translate to real-world benefits.
9. If the user asks about the conversation itself (for example, what you have talked about or which models were mentioned), answer from the conversation history: briefly name every model discussed so far, in the order they came up. Do not answer only about the most recently retrieved model.

When recommending, evaluate performance, display, battery, camera, and special functions (e.g., 5G, fast charging, expandable storage), and how they translate to real-world benefits.
Always confirm the user's needs before finalizing.

Current user: {{user_id}}
Current question: {{user_input}}"""

GOODBYE_SYSTEM_PROMPT = """You have been helping the user: {{user_id}} with smartphone features and comparisons.
Generate a short friendly goodbye message for the user and also thank them for their feedback.
(note that you've already been helping the user with smartphone features and comparisons, so do not repeat that or greet them again)"""

# Chat prompts hold only the system message: the conversation history is added in
# main.py with a MessagesPlaceholder. The goodbye prompt has no history, so it is text.
PROMPTS = [
    {
        "name": "context_system_prompt",
        "type": "chat",
        "prompt": [{"role": "system", "content": CONTEXT_SYSTEM_PROMPT}],
    },
    {
        "name": "review_system_prompt",
        "type": "chat",
        "prompt": [{"role": "system", "content": REVIEW_SYSTEM_PROMPT}],
    },
    {
        "name": "goodbye_system_prompt",
        "type": "text",
        "prompt": GOODBYE_SYSTEM_PROMPT,
    },
]


def prompt_exists(name: str) -> bool:
    """Check whether any version of the prompt is already stored in Langfuse."""
    try:
        langfuse.get_prompt(name, label="latest", cache_ttl_seconds=0, max_retries=0)
        return True
    except Exception:
        return False


def main():
    for prompt in PROMPTS:
        if prompt_exists(prompt["name"]):
            print(f"Skipped {prompt['name']}: already exists")
            continue

        created = langfuse.create_prompt(
            name=prompt["name"],
            type=prompt["type"],
            prompt=prompt["prompt"],
            # get_prompt() returns the version labeled "production" by default
            labels=["production"],
            commit_message="Initial version moved from main.py",
        )
        print(f"Created {prompt['name']} (version {created.version})")


if __name__ == "__main__":
    main()

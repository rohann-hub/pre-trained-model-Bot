import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

conversation_history = []

SYSTEM_PROMPT = """You are a helpful, friendly, and knowledgeable AI assistant.
You answer questions clearly, provide useful information, and engage in natural conversation.
Keep responses concise but thorough."""

MODEL = "llama-3.3-70b-versatile"  # Free & very capable model on Groq


def chat(user_message):
    """Send a message and get a streaming response."""
    conversation_history.append({
        "role": "user",
        "content": user_message
    })

    print("\n🤖 Assistant: ", end="", flush=True)

    full_response = ""

    stream = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": SYSTEM_PROMPT}] + conversation_history,
        max_tokens=1024,
        stream=True
    )

    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            print(delta, end="", flush=True)
            full_response += delta

    print()

    conversation_history.append({
        "role": "assistant",
        "content": full_response
    })

    return full_response


def clear_history():
    """Reset the conversation."""
    global conversation_history
    conversation_history = []
    print("\n✅ Conversation history cleared!\n")


def show_help():
    print("""
┌─────────────────────────────────────┐
│          Available Commands          │
├─────────────────────────────────────┤
│  /clear   - Clear chat history      │
│  /model   - Show current model      │
│  /help    - Show this menu          │
│  /quit    - Exit the chatbot        │
└─────────────────────────────────────┘
""")


def main():
    print(f"""
╔══════════════════════════════════════════╗
║         🤖 Groq AI Chatbot               ║
║   Model : {MODEL}  ║
║   Type /help for commands                ║
╚══════════════════════════════════════════╝
""")

    if not os.getenv("GROQ_API_KEY"):
        print("❌ ERROR: GROQ_API_KEY not found in .env file!")
        print("   Please add your API key to .env and try again.\n")
        return

    print("✅ Groq API key loaded. Chatbot is ready!\n")

    while True:
        try:
            user_input = input("👤 You: ").strip()

            if not user_input:
                continue

            if user_input.lower() == "/quit":
                print("\n👋 Goodbye! Have a great day!\n")
                break
            elif user_input.lower() == "/clear":
                clear_history()
            elif user_input.lower() == "/model":
                print(f"\n🧠 Current model: {MODEL}\n")
            elif user_input.lower() == "/help":
                show_help()
            else:
                chat(user_input)
                print()

        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!\n")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}\n")


if __name__ == "__main__":
    main()
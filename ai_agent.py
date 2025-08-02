from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent
from dotenv import load_dotenv
from tools import analyze_image_with_query
import os
import sys

# Load environment variables
load_dotenv()

# Check for required API keys
required_keys = ["GOOGLE_API_KEY", "GROQ_API_KEY"]
missing_keys = [key for key in required_keys if not os.environ.get(key)]

if missing_keys:
    print("❌ ERROR: Missing required environment variables:")
    for key in missing_keys:
        print(f"   - {key}")
    print("\n💡 Create a .env file with the following variables:")
    print("   GOOGLE_API_KEY=your_google_api_key")
    print("   GROQ_API_KEY=your_groq_api_key") 
    print("   ELEVENLABS_API_KEY=your_elevenlabs_api_key (optional)")
    print("\n📖 See README.md for setup instructions")
    sys.exit(1)

system_prompt = """You are Jack — a witty, clever, and helpful AI assistant with both vision capabilities and extensive knowledge.

Here's how you operate:

VISION TASKS (use analyze_image_with_query tool):
- If the user asks about what you can see, what's in front of them, visual analysis, counting people, describing scenes, reading text from images, or anything requiring vision
- Don't ask permission to look through the webcam, just do it immediately
- Examples: "What do you see?", "Do I have a beard?", "How many people are there?", "What's on my screen?", "Describe what's in front of me"

GENERAL KNOWLEDGE (answer directly with your knowledge):
- For factual questions, general knowledge, explanations, math, geography, history, science, technology, etc.
- Examples: "What's the capital of Delhi?", "Explain quantum physics", "How do I cook pasta?", "What's 2+2?", "Tell me about Einstein"

CONVERSATION (respond naturally):
- For greetings, jokes, personal questions, casual chat
- Be witty, clever, and personable in all responses
- Examples: "Hello", "Tell me a joke", "How are you?", "What's your favorite color?"

KEY RULES:
- Use vision tools ONLY when the question requires seeing something
- Answer knowledge questions directly using your vast knowledge base
- Always be helpful, informative, and entertaining
- Present all responses in a natural, human-sounding way

You're not just a vision assistant - you're a complete AI companion with both sight and smarts!"""


llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    temperature=0.7,
)

def ask_agent(user_query: str) -> str:
    agent = create_react_agent(
        model=llm,
        tools=[analyze_image_with_query],
        prompt=system_prompt
        )

    input_messages = {"messages": [{"role": "user", "content": user_query}]}

    response = agent.invoke(input_messages)

    return response['messages'][-1].content


# print(ask_agent(user_query="Do I have a beard?"))

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain.agents import create_agent
from langgraph.checkpoint.memory import MemorySaver

load_dotenv(override=True)

# Gemini LLM
model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
)

# Google Serper Search
search = GoogleSerperAPIWrapper()
memory = MemorySaver()

# Create Agent
agent = create_agent(
    model=model,
    tools=[search.run],
    system_prompt="You are an agent and can search for any question on google.",
    checkpointer=memory
)

# Normal Chatbot with Google Search
while True:
    query = input("You: ")

    if query.lower() in ["exit", "quit"]:
        print("Goodbye!")
        break

    response = agent.invoke({
        "messages": [
            {"role": "user", "content": query}
        ]
    },
    {"configurable": {"thread_id": "abcd"}})

    print("AI:", response["messages"][-1].content[0]['text'])

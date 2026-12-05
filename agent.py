
import os
from dotenv import load_dotenv

from deepagents import create_deep_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.messages import HumanMessage

from prompts import (
    RAG_WORKFLOW_INSTRUCTIONS,
    SUBAGENT_DELEGATION_INSTRUCTIONS,
    CHUNK_ANALYST_INSTRUCTIONS
)

from tools import search_documentation, backend

load_dotenv()

max_concurrent_analysts = 1

INSTRUCTIONS = (
    RAG_WORKFLOW_INSTRUCTIONS
    + "\n\n"
    + "=" * 80
    + "\n\n"
    + SUBAGENT_DELEGATION_INSTRUCTIONS.format(
        max_concurrent_analysts=max_concurrent_analysts
    )
)

# Gemini model
model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0
)

# Subagent
chunk_analyst_subagent = {
    "name": "chunk-analyst",
    "description": (
        "Analyse one retrieved documentation chunk file. "
        "Pass the user question and a single file path under /retrieved/."
    ),
    "system_prompt": CHUNK_ANALYST_INSTRUCTIONS
}

# Create agent
agent = create_deep_agent(
    model=model,
    tools=[search_documentation],
    backend=backend,
    system_prompt=INSTRUCTIONS,
    subagents=[chunk_analyst_subagent]
)

# Test query
example_query = "CAUSES of climaet change "

result = agent.invoke(
    {"messages": [HumanMessage(content=example_query)]}
)

print(result["messages"][-1].content)

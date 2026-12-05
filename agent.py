

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.messages import HumanMessage

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0
)
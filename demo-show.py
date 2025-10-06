from json import load
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os

load_dotenv()


# Correct environment variable name
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    print("No Gemini API key found.")
    exit(0)

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=GEMINI_API_KEY)


prompt = "What is the capital of the INDIA ?"


print(llm.invoke(prompt).content)

import warnings
warnings.filterwarnings("ignore")

from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END  
from dataclasses import asdict
from state import ResolutionState  
from dotenv import load_dotenv
from utils import select_category
import os

load_dotenv()

chat = ChatOpenAI(temperature=1, api_key=os.environ["OPENAI_API_KEY"])

def analyzer_agent(state):
    # Uses gpt-6-luna to determine the severity of the complaint

    # Set up the message for the openai chat to receive
    template = """Determine the Severity of the following complaint surrounding a {issue} issue within the agricultural supply chain. 
              Rank the severity as either low, medium, high, or critical based off of the following complaint: {complaint}"""
    prompt_template = ChatPromptTemplate.from_template(template)
    message = prompt_template.format_messages(
        issue=state.category,
        complaint=state.complaint_text
    )

    # Get the responce from the model and save it to the state
    responce = chat.invoke(message, model="gpt-6-luna")
    state.severity = select_category(responce.content)
    return state



def investigator_agent():
    pass

def planner_agent():
    pass

def communicator_agent():
    pass

def escalation_manager():
    pass
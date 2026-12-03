import warnings
warnings.filterwarnings("ignore")

from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END  
from dataclasses import asdict
from state import ResolutionState  
from dotenv import load_dotenv
from agent_utils import select_category, select_escalation
from pathlib import Path
import os

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
chat = ChatOpenAI(temperature=1, api_key=os.environ["OPENAI_API_KEY"])
embeddings = OpenAIEmbeddings(api_key=os.environ["OPENAI_API_KEY"])


def analyzer_agent(state: ResolutionState):
    print("Analyzer")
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
    response = chat.invoke(message, model="gpt-6-luna")
    state.severity = select_category(response.content)
    return asdict(state)


def investigator_agent(state: ResolutionState):
    print("Investigator")
    # Investigator Agent which collects the context from the faiss index as context

    # Load the vector database
    vector_store = FAISS.load_local(
        folder_path=BASE_DIR / "rag_database",
        embeddings=embeddings,
        allow_dangerous_deserialization=True
    )

    # Get 3 different documents from the database as context
    sample_text = f"Supplier {state.supplier_id} - Content: {state.complaint_text}"
    context_data = vector_store.similarity_search(sample_text, k=3)

    # Organize the context
    context = "Context: \n"
    for piece in context_data:
        context += piece.page_content + "\n"
    state.context = context
    return asdict(state)


def planner_agent(state: ResolutionState):
    print("Planner")
    # Use gpt-6-luna to create an outline of steps to solve the problem

    # Set up the message for the llm
    template = """Create an step by step outline to solve the following complaint surrounding an {issue} issue within the agricultural supply industry.
                  Use the complaint and the following context to solve the problem to the best of your abilities.
                  Complaint: {complaint}
                  {context}"""
    prompt_template = ChatPromptTemplate.from_template(template)
    message = prompt_template.format_messages(
        issue=state.category,
        complaint=state.complaint_text,
        context=state.context
    )

    # Get response from the LLM
    response = chat.invoke(message, model="gpt-6-luna")
    state.resolution_steps = response.content
    return asdict(state)

def communicator_agent(state: ResolutionState):
    print("Communicator")
    # Draft a responce to the user based off of the outline

    # Set up the message for the llm
    template = """Draft a customer ready responce to the following complaint surrounding an {issue} issue within the agricultural supply chain.
              Use the complaint message and resolution outline to draft a customer ready responce
              Complaint: {complaint}
              Outline: {outline}"""
    prompt_template = ChatPromptTemplate.from_template(template)
    message = prompt_template.format_messages(
        issue=state.category,
        complaint=state.complaint_text,
        outline=state.resolution_steps
    )

    # Prompt the llm for its response
    response = chat.invoke(message, model="gpt-6-luna")
    state.response = response.content
    return asdict(state)

def escalation_agent(state: ResolutionState):
    print("Escalation")

    # Set up template as always
    template = """You must determine whether the following complaint surrounding a {issue} issue within the agricultural supply chain is
                         can be resolved with the following information. You must do this by marking this case as either resolved, non-resolved, or high risk.
                         Resolved cases can be solved by following the steps given, non-resolved needs extra work, high-risk require a lot more work and human intervention.
                         Complaint: {complaint}
                         Resolution Plan: {resolution_plan}
                         Customer Response Draft: {response_draft}"""
    prompt_template = ChatPromptTemplate.from_template(template)
    message = prompt_template.format_messages(
        issue=state.category,
        complaint=state.complaint_text,
        resolution_plan=state.resolution_steps,
        response_draft=state.response
    )

    # Get Message from the LLM and return the response
    response = chat.invoke(message, model="gpt-6-luna")
    state.escalation_status = select_escalation(response.content)
    return asdict(state)

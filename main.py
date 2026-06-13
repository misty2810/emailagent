import os
from dotenv import load_dotenv
from langchain_community.agent_toolkits import GmailToolkit
from langchain_community.tools.gmail.utils import (
    build_resource_service,
    get_gmail_credentials,
)
from langchain_openai import ChatOpenAI

# Load environment variables
load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("The OPENAI_API_KEY environment variable is not set")

os.environ["OPENAI_API_KEY"] = api_key

# Set up Gmail credentials
print("Setting up Gmail credentials...")
credentials = get_gmail_credentials(
    token_file="token.json",
    scopes=["https://mail.google.com/"],
    client_secrets_file="credentials.json",
)

print("Building Gmail API resource...")
api_resource = build_resource_service(credentials=credentials)

print("Initializing Gmail toolkit...")
toolkit = GmailToolkit(api_resource=api_resource)
tools = toolkit.get_tools()

print(f"Available tools: {[tool.name for tool in tools]}")

# Initialize LLM
llm = ChatOpenAI(temperature=0, model="gpt-3.5-turbo")

# Bind tools to the LLM
llm_with_tools = llm.bind_tools(tools)

# Create a simple chain
from langchain_core.messages import HumanMessage, SystemMessage

messages = [
    SystemMessage(content="""You are an email assistant that helps manage emails. 
    You have access to Gmail tools. When asked about emails, use the search tool to find them."""),
    HumanMessage(content="send a email subject is what is ai and how it is helpful? recipient of email is (jangidmisty@gmail.com)")
]

print("\nInvoking LLM with tools...")
response = llm_with_tools.invoke(messages)

print("\n=== Response ===")
print(response)

# If the model wants to use a tool
if response.tool_calls:
    print("\n=== Tool Calls ===")
    for tool_call in response.tool_calls:
        print(f"Tool: {tool_call['name']}")
        print(f"Args: {tool_call['args']}")
        
        # Execute the tool
        tool = next((t for t in tools if t.name == tool_call['name']), None)
        if tool:
            result = tool.invoke(tool_call['args'])
            print(f"Result: {result}")
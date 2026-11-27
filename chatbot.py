import streamlit as st
from dotenv import load_dotenv #load .env into os.enviornment
import os
from langchain_groq import ChatGroq # groq llm integration
# from langchain_community.memory import ConvresationalBufferMemory # memory backend for chat
# from langchain_community.chains import ConversationChain # it wires LLM + Memory
from langchain_classic.memory import ConversationBufferMemory
from langchain_classic.chains import ConversationChain


#load api key

load_dotenv()

load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY") or st.secrets["GROQ_API_KEY"]
os.environ["GROQ_API_KEY"] = groq_api_key
# os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")

#streamlit
st.set_page_config(page_title="💬Chatbot")

st.title("💬 Conversational Chatbot with Message History")

# side bar control

model_name = st.sidebar.selectbox(
    "Please select Groq Model",
    [
     "qwen/qwen3.8-27b",
     "openai/gpt-oss-120b",
     "openai/gpt-oss-20b",
     "openai/gpt-oss-safeguard-20b",
     ]
)

temperature = st.sidebar.slider(
    "Temperature", 0.0,1.0,0.7
)

max_tokens = st.sidebar.slider(
    "Max Tokens", 50,3000,150
)

if "memory" not in st.session_state:
    st.session_state.memory = ConversationBufferMemory(
        return_messages= True
    )

if "history" not in st.session_state:
    st.session_state.history=[]


# user input
user_input = st.chat_input("You: ")

if user_input:
    st.session_state.history.append(("user",user_input))

    llm = ChatGroq(
        model_name = model_name,
        temperature=temperature,
        max_tokens=max_tokens
    )

    # build conversation chain in our memory

    conv = ConversationChain(
        llm=llm,
        memory=st.session_state.memory,
        verbose=True
    )

    #get ai response (memory is updated internally)
    ai_response = conv.predict(input=user_input)

    # append assistant to history
    st.session_state.history.append(("assistant",ai_response))

for role,text in st.session_state.history:
    if role == "user":
        st.chat_message("user").write(text) # user style
    else:
        st.chat_message("assistant").write(text) #assistant style
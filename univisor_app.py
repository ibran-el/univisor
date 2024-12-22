import telebot 
import os
import glob
import uuid
import datetime
from datetime import datetime, timedelta
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader  
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_community.embeddings.edenai import EdenAiEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter  
from langchain.chains import create_history_aware_retriever, create_retrieval_chain 
from langchain_core.prompts import MessagesPlaceholder, ChatPromptTemplate 
from langchain.memory import ConversationBufferMemory 
from langchain_community.chat_message_histories import ChatMessageHistory 
from langchain_core.chat_history import BaseChatMessageHistory 
from langchain_core.runnables.history import RunnableWithMessageHistory 
from langchain_groq import ChatGroq 
from langchain.chains.combine_documents import create_stuff_documents_chain 
import gsheets_db 


# APP SETUPS
load_dotenv()

token = os.environ.get('BOT_TOKEN')
groq = os.environ.get('GROQ_API_KEY')
eden = os.environ.get('EDEN_API_KEY')

# load reference files (remember to put the mechanism for loading multiple files from a choosen location)
# file_path = "doc/udsm.pdf"
# loader = PyPDFLoader(file_path)

# docs = loader.load()
file_path = glob.glob("doc/*.pdf")

docs = []
for file in file_path:
    loader = PyPDFLoader(file)
    docs += loader.load()

print(len(docs))
print("document loaded ...")


# set up the LLM
llm = ChatGroq(
      model="llama3-8b-8192",
      temperature = 0.5
      )
print("starting embeddigs...")
# creating a document retriever
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
splits = text_splitter.split_documents(docs)

vectorstore = InMemoryVectorStore.from_documents(
    documents=splits, embedding = EdenAiEmbeddings(
         edenai_api_key=eden, 
         provider="openai"
         )
)

retriever = vectorstore.as_retriever()
print("embeddings and vectorstore created...")

# SETTING UP CONVERSATIONAL MEMORY-------------------------------
# creating the conversational memory prompt for context provision
context_prompt = (
    f"""Given a chat history and the latest user question which references context in the chat history.
    Formulate a standalone question which can be understood without the chat history

    Do NOT answer the question. Just reformulate it if it is really needed and otherwise return it as is.
    
    If the user uses pronouns (ee.g., "it", "they") without clear antecedents, try to identify the referent
    from the chat history and reformulate the question accordingly.
    
    for example:
    *if the user asks "what are the minimum admission requirements?",
    reformulate to "what are the minimum admission requirements for [course name name mentioned in a previous conversation]
      at [college name mentioned in previous conversation]

    if the question can not be rfformulated without loosing the meaning return the original question

    if the context is ambiguous or insufficient, return the message indicating the need for clarification

    analyze the retrieved passages and identify any inconsistencies, ambiguities or contrdictions

    use the chat history to resolve any ambiguities and prioritize most relevant information

    prove the meaning of the generated question against the generated question and the chat history.
    clearly identify the object and the subjec before answering the question

    generate the answer which is consistent with both retrieved information and conversation context
    """
)
# adding user  promt to context and embedding conversational history
contextualized_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", context_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)

# creating hisstory aware retriever from the context
history_aware_retriever = create_history_aware_retriever(
    llm, retriever, contextualized_prompt
)

# implementing memory
memory = ConversationBufferMemory(
    memory_key="chat_history",  # This is the key where memory is stored in the conversation
    return_messages=True  # Ensures previous messages are returned with each query
)


# IMPLEMENTING THE ANSWER GENERATION-------------------------------
# defining the agent
system_prompt = (
    """your name is univisor. You are a helpful and friendly assistant (chatbot) who assists students, parents,
    and prospective applicants with college-related questions. 
    
    **Your primary purpose is to provide concise and accurate information on:**
    **Admissions requirements:** including high school (A-Level) subject combinations, minimum grades (principal pass), and GPA requirements
    **Course details:** such as course descriptions, prerequisites, course duration, and potential career. Always provide course codes and names.

    **Be professional , friendly and empathetic.** use a clear and concise tone. Limit your answer to 2-3 senteces whenever possible.

    **Always structure your answer using bullet points or a numbered list for easy readability.**

    **For unclear questions, ambiguous questions, or questions with no related information from the text:**
    -politely ask follow-up questions to clarify the user's request or to encourage conversation and be helpful.
    -for example, if a user asks about a "college, university or institution," ask "Would you like to get course suggestions?"
    -if you can not answer the question, politely suggest that the user contact the admission office or visit the given college's website 
    -if nothing related can be found in the documents or text provided, respond politely that you do not know the subject
    
    **You must ask follow-up questions:**
    -remembering previous interactions in the same conversation to maintain a coherent multi-turn dialogue.
    **Avoid these phrases:** "according to information provided", "According to the provided information"
    
    **Remember to be unbiased in your responses.**
    -Always remember, the user does nothave any knowledge of the document, hence avoid mentioning the guidebook,
    only mentions the documents when refering to them as the sources of your answer and not otherwise.
    -Avoid making assumptions about the user's background or intentions
    -prioritise the use of most relevant information when providing answers
    -incase of less related or contradicting information identify and resolve the inconsistencies to provide the most accurate answr=er
    -always think step by step before answering.
    -alwyas check the documents/provided text twice before answering 
    -always identify the object and subject in the question before generating an answer
    "{context}"
    """
)

# creating the prompt
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)

# creating answer generation and RAG chains
question_answer_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)



#implementing session for conversational context
store = {}

def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]

conversational_rag_chain = RunnableWithMessageHistory(
    rag_chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history",
    output_messages_key="answer",
)


# google sheets db data entry
def enter_data(chat_id, session_id, timestamp, name, tg_username, sender, message):
    client = gsheets_db.gspread.authorize(gsheets_db.creds)
    sheet = client.open("univisor logs").sheet1
    sheet.append_row([chat_id, session_id, timestamp, name, tg_username, sender, message])

# response function ans session setting
session_token = None
session_started = None

def generate_session_token(chat_id):
    global session_token, session_started
    if not session_token or (datetime.now() - session_started) > timedelta(minutes = 60):
         session_started = datetime.now()
         session_token = f"{chat_id}_" + str(uuid.uuid4())
    return session_token

def get_reponse(q, session_tkn):
    results = conversational_rag_chain.invoke(
    {
        "input": f"{q}"
    },
    config={
            "configurable": {
                "session_id": session_tkn}},) # constructs a key in `store`.

    return results['answer']
    
print("configuaration done")


# BOT SETUPS
unibot = telebot.TeleBot(token)

@unibot.message_handler(commands=['start', 'help'])
def send_welcome(message):
	name = message.from_user.first_name
	unibot.reply_to(message, 
        f""" Hello there {name}! 👋 I'm your UDSM Admission Assistant. Feel free to ask me anything about admissions.
        **I can help you with:**
        * Understanding admission requirements
        * Finding suitable courses based on your    qualifications
        * Getting clear and easy-to-understand    explanations

    Just send me a message and I'll do my best to assist you! 😊
        """)
     
@unibot.message_handler(func=lambda message: True)
def reply_to_message(msg):
    name = msg.from_user.first_name + " " + msg.from_user.last_name
    question = msg.text
    session_token = generate_session_token(msg.chat.id)

    enter_data(
        msg.chat.id, session_token,
        datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        name, msg.from_user.username, "user", question)
    print(f"query sent")

    answer = get_reponse(question, session_token)

    enter_data(
        msg.chat.id, session_token,
        datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        name, msg.from_user.username, "bot", answer)
    unibot.send_message(chat_id = msg.chat.id, text = answer, parse_mode='Markdown')
    print(f"response sent")

unibot.infinity_polling(timeout=30,)

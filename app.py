import os
from dotenv import load_dotenv
import json
import uuid
import datetime
import time
import gradio as gr

# LangChain / vector store
# LangChain imports
from langchain_openai import OpenAIEmbeddings
from langchain_community.chat_models import ChatOpenAI
from langchain.chains import ConversationalRetrievalChain
from langchain_community.document_loaders.csv_loader import CSVLoader
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain.prompts import load_prompt
from langchain.text_splitter import CharacterTextSplitter
from langchain.schema import Document

# Firebase
import firebase_admin
from firebase_admin import credentials
from firebase_admin import firestore

# ------------- Helpers -------------
def is_valid_json(data: str) -> bool:
    try:
        json.loads(data)
        return True
    except json.JSONDecodeError:
        return False

# ------------- Env / Paths -------------
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
prompt_template_path = os.path.join(BASE_DIR, "templates", "template.json")
faiss_index_path = os.path.join(BASE_DIR, "faiss_index")
csv_source_path = os.path.join(BASE_DIR, "data", "scrapped data.csv")
# If you have a resume PDF for Tejas, put it here:
pdf_source_path = os.path.join(BASE_DIR, "data", "resume.pdf")
# Optional hero image (ignored if missing)
hero_image_path = os.path.join(BASE_DIR, "image", "jpg_44-2.jpg")

load_dotenv()


openai_api_key = os.getenv("OPENAI_API_KEY")

# Firebase credentials: set env var "firebase_json_key" to the JSON content
firebase_json_key = os.getenv("firebase_json_key")
db = None
if firebase_json_key:
    try:
        firebase_credentials = json.loads(firebase_json_key)
        cred = credentials.Certificate(firebase_credentials)
        # Initialize only once
        if not firebase_admin._apps:
            firebase_admin.initialize_app(cred)
        db = firestore.client()
    except Exception as e:
        print("Failed to connect to Firebase:", e)

conversations_collection = db.collection("conversations") if db else None

# ------------- Firestore Storage -------------
def store_conversation(conversation_id, user_message, bot_message, answered):
    if not conversations_collection:
        return  # No-op if Firebase unavailable
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    data = {
        "conversation_id": conversation_id,
        "timestamp": timestamp,
        "user_message": user_message,
        "bot_message": bot_message,
        "answered": answered,
    }
    try:
        conversations_collection.add(data)
    except Exception as e:
        print("Failed to store conversation:", e)

# ------------- Embeddings / Vector Store -------------
embeddings = OpenAIEmbeddings(
    openai_api_key=openai_api_key,
    model="text-embedding-3-small"  # Using the latest embedding model
)

# Build / load FAISS
def build_or_load_faiss():
    if os.path.exists(faiss_index_path):
        # Uses allow_dangerous_deserialization=True per your original code
        return FAISS.load_local(
            faiss_index_path,
            embeddings,
            allow_dangerous_deserialization=True
        )

    # Otherwise, try creating it from provided sources
    text_splitter = CharacterTextSplitter(separator="\n", chunk_size=400, chunk_overlap=40)

    docs = []
    # Load PDF if present
    if os.path.exists(pdf_source_path):
        pdf_loader = PyPDFLoader(pdf_source_path)
        docs.extend(pdf_loader.load_and_split(text_splitter=text_splitter))

    # Load CSV if present
    if os.path.exists(csv_source_path):
        csv_loader = CSVLoader(file_path=csv_source_path, encoding="utf-8")
        docs.extend(csv_loader.load())

    # If no sources exist, seed with a minimal doc about Tejas so FAISS can be built
    if not docs:
        docs = [
            Document(
                page_content=(
                    "This knowledge base is about Tejas Ac. "
                    "Ask about Tejas's background, skills, and experience."
                ),
                metadata={"source": "seed"}
            )
        ]

    vectors = FAISS.from_documents(docs, embeddings)
    vectors.save_local(faiss_index_path)
    return vectors

vectors = build_or_load_faiss()
retriever = vectors.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3, "include_metadata": True, "score_threshold": 0.6},
)

# ------------- Prompt / Chain -------------
prompt = load_prompt(prompt_template_path)

# NOTE: Keeping your original model/reference
llm = ChatOpenAI(
    temperature=0.5,
    model_name="gpt-3.5-turbo-0125",
    openai_api_key=openai_api_key
)

chain = ConversationalRetrievalChain.from_llm(
    llm=llm,
    retriever=retriever,
    return_source_documents=True,
    verbose=True,
    chain_type="stuff",
    max_tokens_limit=4097,
    combine_docs_chain_kwargs={"prompt": prompt},
)

SYSTEM_INSTRUCTIONS = (
    "You are a Resume Bot, a comprehensive, interactive resource for exploring Tejas Ac’s "
    "background, skills, and expertise. Be polite and provide answers based on the provided "
    "context only. Only answer questions relevant to Tejas and his work experience. "
    "Answer questions if they are ONLY regarding Tejas Ac. If the question is not relevant "
    "to Tejas, reply that you are a Resume bot. You can make up projects with the skills and "
    "projects Tejas has if the question requests a skill set related to data science, "
    "machine learning, database management, or computer science."
)

WELCOME_MESSAGE = (
    "Welcome! I'm **Resume Bot** for **Tejas Ac**. Ask about Tejas’s background, skills, "
    "projects, tools, certifications, or goals. I’ll use my knowledge base to answer.\n\n"
    "Examples you can ask:\n"
    "- What is Tejas’s educational background?\n"
    "- Summarize Tejas’s recent projects.\n"
    "- What tools and languages does Tejas use?\n"
    "- What domains has Tejas worked in?\n"
)

DISCLAIMER_MD = (
    "### ⚠️ Disclaimer\n"
    "This bot uses an LLM (GPT-3.5-turbo) to answer questions about **Tejas Ac**. "
    "Conversations may be stored for quality and improvement. Please keep questions professional."
)

# ------------- Chat Logic -------------
def run_chain(user_query, history_for_chain):
    """
    history_for_chain: list of (user, assistant) tuples used by LangChain.
    Returns: (display_text, answered_flag, suggested_questions_list)
    """
    try:
        result = chain({
            "system": SYSTEM_INSTRUCTIONS,
            "question": user_query,
            "chat_history": history_for_chain or [],
        })
    except Exception as e:
        print("Error from chain:", e)
        return (
            "Hmm... Something went wrong running the chain. Please try again.",
            "false",
            []
        )

    # Expecting JSON string in result["answer"]
    answer_raw = result.get("answer", "")
    if is_valid_json(answer_raw):
        data = json.loads(answer_raw)
    else:
        data = {
            "answered": "false",
            "response": (
                "Hmm... Something is not right. I'm experiencing technical difficulties. "
                "Try asking your question again or ask another question."
            ),
            "questions": []
        }

    answered = data.get("answered", "false")
    response = data.get("response", "")
    questions = data.get("questions", []) or []

    if ('I am tuned to only answer questions' in response) or (response.strip() == ""):
        fallback = (
            'Unfortunately, I can’t answer this question. My capabilities are limited to '
            'providing information about **Tejas Ac**. I can answer questions like:\n'
            '- What is Tejas’s educational background?\n'
            '- Can you list Tejas’s professional experience?\n'
            '- What skills does Tejas possess?\n'
        )
        return (fallback, answered, [])

    # Otherwise, add “What else” footer with suggested follow-ups
    if questions:
        q_md = "\n".join(f"- {q}" for q in questions)
        response = f"{response}\n\n**What else would you like to know about Tejas?** You can ask:\n{q_md}"

    return (response, answered, questions)

def respond(user_message, chat_history, history_for_chain, conv_id):
    """
    Gradio event handler.
    - chat_history: list[(user, bot)]
    - history_for_chain: same structure used by LangChain
    - conv_id: str
    """
    if conv_id is None or conv_id == "":
        conv_id = str(uuid.uuid4())

    # Run chain
    display_text, answered_flag, _ = run_chain(user_message, history_for_chain)

    # Update histories
    new_chat_history = (chat_history or []) + [(user_message, display_text)]
    new_history_for_chain = (history_for_chain or []) + [(user_message, display_text)]

    # Store to Firestore (best-effort)
    try:
        store_conversation(conv_id, user_message, display_text, answered_flag)
    except Exception as e:
        print("Store conversation error:", e)

    return new_chat_history, new_history_for_chain, conv_id, ""

def clear_chat():
    return [], [], str(uuid.uuid4()), ""

# ------------- UI (Gradio) -------------
with gr.Blocks(title="TejasGPT - Tejas Ac’s Resume Bot") as demo:
    # Optional hero image
    if os.path.exists(hero_image_path):
        gr.Image(value=hero_image_path, show_label=False, interactive=False)

    gr.Markdown("# TejasGPT – Tejas Ac’s Resume Bot")
    with gr.Accordion("Disclaimer", open=False):
        gr.Markdown(DISCLAIMER_MD)

    chatbot = gr.Chatbot(
        value=[(None, WELCOME_MESSAGE)],
        height=500,
        show_copy_button=True
    )

    with gr.Row():
        msg = gr.Textbox(
            placeholder="Ask about Tejas (skills, projects, tools, experience)...",
            autofocus=True,
            scale=4
        )
        send_btn = gr.Button("Send", variant="primary", scale=1)
        clear_btn = gr.Button("Clear")

    # Hidden state
    state_history_for_chain = gr.State([])
    state_conv_id = gr.State(str(uuid.uuid4()))

    # Wire events
    send_btn.click(
        fn=respond,
        inputs=[msg, chatbot, state_history_for_chain, state_conv_id],
        outputs=[chatbot, state_history_for_chain, state_conv_id, msg]
    )
    msg.submit(
        fn=respond,
        inputs=[msg, chatbot, state_history_for_chain, state_conv_id],
        outputs=[chatbot, state_history_for_chain, state_conv_id, msg]
    )
    clear_btn.click(
        fn=clear_chat,
        inputs=[],
        outputs=[chatbot, state_history_for_chain, state_conv_id, msg]
    )

if __name__ == "__main__":
    # You can pass server_name / server_port if needed
    demo.launch()

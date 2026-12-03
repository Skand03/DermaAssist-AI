import os
import io
import base64
import tempfile

import streamlit as st
from dotenv import load_dotenv
from PIL import Image
from groq import Groq

from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.prompts import ChatPromptTemplate


# =========================================================
# 1. CONFIGURATION
# =========================================================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    try:
        GROQ_API_KEY = st.secrets.get("GROQ_API_KEY")
    except FileNotFoundError:
        pass

# This model supports both text and image inputs on Groq.
MODEL_NAME = "qwen/qwen3.8-27b"

st.set_page_config(
    page_title="DermaAssist AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ChatGPT-like layout: keep the chat composer at the bottom.
st.markdown(
    """
    <style>
    .block-container {
        max-width: 1100px;
        padding-top: 1.5rem;
        padding-bottom: 6rem;
    }
    [data-testid="stChatMessage"] {
        padding: 0.8rem 0;
    }
    [data-testid="stChatInput"] {
        padding-bottom: 1rem;
    }
    .app-subtitle {
        color: #9CA3AF;
        margin-top: -0.6rem;
        margin-bottom: 1.2rem;
    }
    .image-panel {
        border: 1px solid rgba(128, 128, 128, 0.28);
        border-radius: 16px;
        padding: 1rem;
        min-height: 150px;
    }
    .image-help {
        color: #9CA3AF;
        font-size: 0.88rem;
        margin-top: -0.35rem;
    }
    div[data-testid="stForm"] {
        border: 1px solid rgba(128, 128, 128, 0.28);
        border-radius: 16px;
        padding: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 2. API AND MODEL INITIALIZATION
# =========================================================

if not GROQ_API_KEY:
    st.error("GROQ_API_KEY was not found. Set it in your .env file or Streamlit Cloud secrets.")
    st.stop()


@st.cache_resource
def get_groq_client(api_key):
    return Groq(api_key=api_key)


@st.cache_resource
def load_embedding_model():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


@st.cache_resource
def load_llm(api_key):
    return ChatGroq(
        model=MODEL_NAME,
        temperature=0,
        api_key=api_key,
    )


groq_client = get_groq_client(GROQ_API_KEY)
embedding_model = load_embedding_model()
llm = load_llm(GROQ_API_KEY)


# =========================================================
# 3. SESSION STATE
# =========================================================

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "knowledge_ready" not in st.session_state:
    st.session_state.knowledge_ready = False

if "chat_history" not in st.session_state:
    # Each item: role, content, and optional retrieved sources.
    st.session_state.chat_history = []

if "active_page" not in st.session_state:
    st.session_state.active_page = "Chat"


# =========================================================
# 4. SIDEBAR
# =========================================================

with st.sidebar:
    st.title("🩺 DermaAssist AI")
    st.caption("Multimodal skin-health information assistant")
    st.divider()

    st.subheader("Navigation")
    selected_page = st.radio(
        "Choose a section",
        ["Chat", "Skin Image Analysis"],
        key="active_page",
        label_visibility="collapsed",
    )

    st.divider()
    st.subheader("📚 Dermatology Knowledge Base")

    uploaded_pdfs = st.file_uploader(
        "Upload dermatology PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload trusted dermatology educational documents.",
        key="dermatology_pdfs",
    )

    build_clicked = st.button(
        "Build Knowledge Base",
        use_container_width=True,
        type="primary",
    )

    if build_clicked:
        if not uploaded_pdfs:
            st.error("Please upload at least one PDF document.")
        else:
            all_documents = []
            progress = st.progress(0)
            status = st.empty()

            try:
                for index, uploaded_pdf in enumerate(uploaded_pdfs):
                    status.write(f"Reading: {uploaded_pdf.name}")

                    temp_path = None
                    try:
                        with tempfile.NamedTemporaryFile(
                            delete=False,
                            suffix=".pdf",
                        ) as temp_file:
                            temp_file.write(uploaded_pdf.getvalue())
                            temp_path = temp_file.name

                        # PyMuPDFLoader uses the already-installed pymupdf package.
                        loader = PyMuPDFLoader(temp_path)
                        documents = loader.load()

                        for document in documents:
                            document.metadata["source"] = uploaded_pdf.name

                        all_documents.extend(documents)

                    finally:
                        if temp_path and os.path.exists(temp_path):
                            os.remove(temp_path)

                    progress.progress((index + 1) / len(uploaded_pdfs))

                if not all_documents:
                    st.error("No readable text was found in the uploaded PDFs.")
                else:
                    splitter = RecursiveCharacterTextSplitter(
                        chunk_size=800,
                        chunk_overlap=150,
                    )
                    chunks = splitter.split_documents(all_documents)

                    new_vector_store = InMemoryVectorStore(
                        embedding=embedding_model
                    )
                    new_vector_store.add_documents(chunks)

                    st.session_state.vector_store = new_vector_store
                    st.session_state.knowledge_ready = True
                    st.session_state.chat_history = []

                    status.success(
                        f"Knowledge base ready: {len(chunks)} chunks indexed "
                        f"from {len(uploaded_pdfs)} PDF(s)."
                    )

            except Exception as error:
                st.error(f"Knowledge base error: {error}")

    if st.session_state.knowledge_ready:
        st.success("Knowledge base is ready.")
    else:
        st.info("Upload PDFs and build your knowledge base to start RAG chat.")

    st.divider()
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

    st.caption(
        "Educational information only. Not a diagnostic tool or a substitute "
        "for professional medical care."
    )


# =========================================================
# 5. RAG RETRIEVAL AND RESPONSE
# =========================================================

def retrieve_documents(query, k=4):
    vector_store = st.session_state.vector_store

    if vector_store is None:
        return []

    return vector_store.similarity_search(query, k=k)


def generate_rag_answer(question, previous_messages=None):
    retrieved_docs = retrieve_documents(question, k=4)

    if not retrieved_docs:
        return (
            "I could not find relevant information in the uploaded "
            "dermatology documents. Please try another question or upload "
            "a relevant trusted document."
        ), []

    context = "\n\n".join(
        [
            (
                f"Source: {doc.metadata.get('source', 'Unknown')}\n"
                f"Page: {int(doc.metadata.get('page', 0)) + 1}\n"
                f"Content: {doc.page_content}"
            )
            for doc in retrieved_docs
        ]
    )

    history_text = ""
    if previous_messages:
        recent_messages = previous_messages[-6:]
        history_text = "\n".join(
            f"{message['role'].capitalize()}: {message['content']}"
            for message in recent_messages
        )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
You are DermaAssist AI, an assistant providing general educational
skin-health information.

Use the supplied dermatology context as the primary source.

Rules:
1. Prioritize information found in the retrieved context.
2. Do not invent medical facts, sources, or citations.
3. If the context does not contain the answer, say so clearly.
4. Do not diagnose a medical condition from symptoms or images.
5. Do not prescribe medications or personalized treatments.
6. Explain medical terminology in accessible language.
7. Encourage consultation with a qualified dermatologist for personal
   medical concerns.
8. Clearly distinguish educational information from medical advice.
9. Treat the conversation history as context for follow-up questions,
   not as a medical source.
10. If the user describes rapidly changing lesions, bleeding, severe pain,
    or a persistent non-healing wound, recommend prompt professional
    medical evaluation.
                """,
            ),
            (
                "human",
                """
Recent conversation:
{history}

Retrieved dermatology context:
{context}

User question:
{question}

Give a clear, helpful, context-grounded answer.
                """,
            ),
        ]
    )

    response = (prompt | llm).invoke(
        {
            "history": history_text or "No previous conversation.",
            "context": context,
            "question": question,
        }
    )

    return response.content, retrieved_docs


# =========================================================
# 6. IMAGE ANALYSIS
# =========================================================

def analyze_skin_image(image_bytes, user_question):
    base64_image = base64.b64encode(image_bytes).decode("utf-8")

    image_prompt = f"""
You are DermaAssist AI, providing general educational skin-health information.

Examine the uploaded image and describe only visible characteristics.

User question:
{user_question}

Follow these rules:
1. Describe visible color, shape, texture, and approximate location only
   when these features can reasonably be observed.
2. Mention image quality limitations, lighting, blur, and angle when relevant.
3. Do not identify or diagnose a disease from the image.
4. Do not estimate cancer risk or claim that a lesion is benign or malignant.
5. Do not prescribe medications or treatment.
6. Do not claim certainty about the cause of visible features.
7. Explain that a qualified dermatologist must assess personal skin concerns.
8. If the image is unclear or does not show skin, state that.
9. If the user reports rapid changes, bleeding, pain, or a concerning wound,
   advise prompt professional medical evaluation.

Use these headings:
- Visible observations
- Image limitations
- General educational information
- Recommended next step
"""

    response = groq_client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": image_prompt,
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{base64_image}"
                        },
                    },
                ],
            }
        ],
        temperature=0,
        max_completion_tokens=1200,
    )

    return response.choices[0].message.content


# =========================================================
# 7. MAIN PAGE HEADER AND DISCLAIMER
# =========================================================

st.title("🩺 DermaAssist AI")
st.markdown(
    '<p class="app-subtitle">Your AI-powered skin-health information assistant</p>',
    unsafe_allow_html=True,
)

st.warning(
    "**Medical information disclaimer:** This application is for educational "
    "purposes only. It cannot diagnose skin conditions, determine whether a "
    "lesion is benign or malignant, or replace professional medical advice. "
    "Do not delay medical evaluation based on its output."
)


# =========================================================
# 8. CHAT PAGE
# =========================================================

if selected_page == "Chat":
    st.subheader("💬 Dermatology Assistant")

    if not st.session_state.knowledge_ready:
        st.info(
            "Upload dermatology PDFs in the sidebar and click "
            "**Build Knowledge Base** to start asking document-based questions."
        )

    # Render all previous messages in chronological order.
    for message_index, message in enumerate(st.session_state.chat_history):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            # Sources are stored with the corresponding assistant message.
            if message.get("sources"):
                with st.expander("📄 Retrieved document sources"):
                    for source_index, doc in enumerate(message["sources"], start=1):
                        source_name = doc.metadata.get("source", "Unknown")
                        page_number = int(doc.metadata.get("page", 0)) + 1

                        st.markdown(
                            f"**{source_index}. {source_name} — Page {page_number}**"
                        )
                        st.caption(doc.page_content)
                        if source_index < len(message["sources"]):
                            st.divider()

    # Keep this at the main page level so Streamlit anchors it at the bottom.
    question = st.chat_input(
        "Ask a question about skin health or your uploaded documents...",
        key="rag_chat_input",
        disabled=not st.session_state.knowledge_ready,
    )

    if question:
        # Save and display the user's message.
        st.session_state.chat_history.append(
            {
                "role": "user",
                "content": question,
            }
        )

        with st.chat_message("user"):
            st.markdown(question)

        # Generate the assistant response and preserve its sources.
        with st.chat_message("assistant"):
            with st.spinner("Searching your dermatology documents..."):
                try:
                    previous_messages = st.session_state.chat_history[:-1]
                    answer, sources = generate_rag_answer(
                        question,
                        previous_messages=previous_messages,
                    )

                    st.markdown(answer)

                    if sources:
                        with st.expander("📄 Retrieved document sources"):
                            for source_index, doc in enumerate(sources, start=1):
                                source_name = doc.metadata.get("source", "Unknown")
                                page_number = int(doc.metadata.get("page", 0)) + 1

                                st.markdown(
                                    f"**{source_index}. {source_name} — Page {page_number}**"
                                )
                                st.caption(doc.page_content)
                                if source_index < len(sources):
                                    st.divider()

                    st.session_state.chat_history.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "sources": sources,
                        }
                    )

                except Exception as error:
                    error_message = f"Sorry, I encountered an error: {error}"
                    st.error(error_message)
                    st.session_state.chat_history.append(
                        {
                            "role": "assistant",
                            "content": error_message,
                            "sources": [],
                        }
                    )


# =========================================================
# 9. SKIN IMAGE ANALYSIS PAGE
# =========================================================

elif selected_page == "Skin Image Analysis":
    st.subheader("🖼️ Skin Image Analysis")
    st.markdown(
        '<p class="app-subtitle">Upload a skin image and ask a question about '
        'the visible features.</p>',
        unsafe_allow_html=True,
    )

    st.info(
        "This feature provides general educational observations only. "
        "It cannot identify a disease or provide a diagnosis."
    )

    image_col, question_col = st.columns([1.05, 0.95], gap="large")

    with image_col:
        st.markdown("#### 1. Upload an image")
        uploaded_image = st.file_uploader(
            "Choose a JPG or PNG image",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=False,
            key="skin_image_uploader",
            help="Use a clear, well-lit image. Avoid including faces or identifying details.",
        )

        image = None
        normalized_image_bytes = None

        if uploaded_image is not None:
            try:
                original_bytes = uploaded_image.getvalue()

                # Verify the file before attempting to display or process it.
                test_image = Image.open(io.BytesIO(original_bytes))
                test_image.verify()

                image = Image.open(io.BytesIO(original_bytes)).convert("RGB")

                # Normalize to JPEG so the API payload and MIME type always match.
                image_buffer = io.BytesIO()
                image.save(image_buffer, format="JPEG", quality=90)
                normalized_image_bytes = image_buffer.getvalue()

                st.image(
                    image,
                    caption="Image preview",
                    use_container_width=True,
                )

                st.caption(
                    f"Image size: {image.width} × {image.height} pixels"
                )

                if len(normalized_image_bytes) > 15 * 1024 * 1024:
                    st.error(
                        "This image is too large after processing. "
                        "Please upload a smaller image."
                    )
                    normalized_image_bytes = None

            except Exception:
                st.error(
                    "Unable to read this file. Please upload a valid JPG or PNG image."
                )
                normalized_image_bytes = None
        else:
            st.markdown(
                '<div class="image-panel">'
                '<p><strong>No image selected</strong></p>'
                '<p class="image-help">Your image preview will appear here after upload.</p>'
                '</div>',
                unsafe_allow_html=True,
            )

    with question_col:
        st.markdown("#### 2. Ask about the image")

        # Streamlit forms allow Ctrl+Enter to submit a text_area.
        # Keeping the question and submit button in one form gives predictable
        # keyboard behavior and prevents a rerun on every keystroke.
        with st.form("image_analysis_form", clear_on_submit=False):
            image_question = st.text_area(
                "Your question",
                placeholder=(
                    "Example: Describe the visible color, shape, texture, "
                    "and location of the area."
                ),
                height=170,
                key="skin_image_question",
                help="Press Ctrl+Enter to submit, or use the Analyze Image button.",
            )

            analyze_clicked = st.form_submit_button(
                "🔍 Analyze Image",
                type="primary",
                use_container_width=True,
            )

        st.markdown(
            '<p class="image-help">Keyboard shortcut: Ctrl + Enter</p>',
            unsafe_allow_html=True,
        )

    if analyze_clicked:
        if uploaded_image is None:
            st.warning("Please upload an image before starting the analysis.")
        elif normalized_image_bytes is None:
            st.warning("Please upload a valid image that is within the size limit.")
        else:
            with st.spinner("Analyzing visible image features..."):
                try:
                    result = analyze_skin_image(
                        normalized_image_bytes,
                        image_question.strip()
                        or "Describe the visible skin characteristics.",
                    )

                    st.divider()
                    st.markdown("### Analysis results")
                    st.markdown(result)

                except Exception as error:
                    st.error(f"Image analysis error: {error}")

    elif uploaded_image is None:
        st.caption(
            "After uploading an image, enter your question and submit it "
            "using Ctrl + Enter or the Analyze Image button."
        )


# =========================================================
# 10. FOOTER
# =========================================================

st.divider()
st.caption(
    "DermaAssist AI | Educational skin-health information only. "
    "Not a diagnostic tool or substitute for professional medical care."
)

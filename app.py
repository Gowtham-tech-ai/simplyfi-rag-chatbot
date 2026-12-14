import streamlit as st

from src.embeddings import load_embedding_model
from src.retriever import (
    load_vector_store,
    retrieve_documents,
    FALLBACK_RESPONSE
)
from src.llm import generate_answer


# ---------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------

st.set_page_config(
    page_title="SimplyFI | Dataset RAG Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ---------------------------------------
# CUSTOM CSS
# ---------------------------------------


st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    max-width: 1100px;
}

.chat-title {
    font-size: 32px;
    font-weight: 700;
    color: #60a5fa;
}

.chat-subtitle {
    color: #94a3b8;
    font-size: 15px;
}

.stChatMessage {
    border-radius: 12px;
}

[data-testid="stSidebar"] {
    background-color: #eef2ff;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] li,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span {
    color: #172554 !important;
}

</style>
""", unsafe_allow_html=True)


# ---------------------------------------
# LOAD RAG COMPONENTS
# ---------------------------------------

@st.cache_resource
def load_rag_components():

    model = load_embedding_model()

    index, documents, bm25 = load_vector_store()

    return model, index, documents, bm25


# ---------------------------------------
# HEADER
# ---------------------------------------

st.markdown(
    '<div class="chat-title">SimplyFI Dataset Chatbot</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="chat-subtitle">'
    'Retrieval-Augmented Generation powered by '
    'Sentence Transformers, FAISS, BM25 and Groq.'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ---------------------------------------
# SIDEBAR
# ---------------------------------------

with st.sidebar:

    st.title("🤖 RAG Assistant")

    st.markdown(
        "Ask questions and receive answers "
        "grounded in the supplied FAQ dataset."
    )

    st.divider()

    st.subheader("System Information")

    st.write("**Dataset:** SMU FAQ")
    st.write("**Records:** 250")
    st.write("**Embedding:** all-MiniLM-L6-v2")
    st.write("**Vector Database:** FAISS")
    st.write("**Keyword Search:** BM25")
    st.write("**LLM:** Groq")
    
    st.divider()

    st.caption(
        "Dataset source: Saint Mary's University FAQ. "
        "This is an academic demonstration dataset, "
        "not an official SimplyFI dataset."
    )

    if st.button("Clear Conversation", use_container_width=True):

        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Hello! I am your dataset chatbot. "
                    "Ask me anything about the available FAQ data."
                ),
                "sources": []
            }
        ]

        st.rerun()


# ---------------------------------------
# SESSION STATE
# ---------------------------------------

if "messages" not in st.session_state:

    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hello! 👋 Welcome to the SimplyFI Dataset Chatbot.\n\n"
                "Ask me a question about the university FAQ dataset. "
                "I will answer using the retrieved dataset information."
            ),
            "sources": []
        }
    ]


# ---------------------------------------
# LOAD MODEL AND VECTOR STORE
# ---------------------------------------

try:

    with st.spinner("Loading chatbot components..."):

        model, index, documents, bm25 = load_rag_components()

    st.success("Chatbot is ready!")

except Exception as error:

    st.error(
        "Unable to initialize the chatbot. "
        "Please check the dataset, vector store and environment."
    )

    st.exception(error)

    st.stop()


# ---------------------------------------
# DISPLAY CHAT HISTORY
# ---------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        sources = message.get("sources", [])

        if sources:

            with st.expander(
                f"View retrieved sources ({len(sources)})"
            ):

                for source in sources:

                    st.markdown(
                        f"**Source ID:** {source['source_id']}"
                    )

                    st.write(
                        f"Semantic similarity: "
                        f"{source['score']:.4f}"
                    )

                    st.write(
                        f"BM25 score: "
                        f"{source['keyword_score']:.4f}"
                    )

                    st.text(source["text"])

                    st.divider()


# ---------------------------------------
# CHAT INPUT
# ---------------------------------------

user_question = st.chat_input(
    "Ask a question about the FAQ dataset..."
)


# ---------------------------------------
# PROCESS USER QUESTION
# ---------------------------------------

if user_question:

    st.session_state.messages.append({
        "role": "user",
        "content": user_question,
        "sources": []
    })

    with st.chat_message("user"):

        st.markdown(user_question)

    with st.chat_message("assistant"):

        with st.spinner("Searching dataset and generating answer..."):

            try:

                # Retrieve relevant records
                results = retrieve_documents(
                    user_question,
                    model,
                    index,
                    documents,
                    bm25,
                    top_k=3
                )

                # Generate answer only when results exist
                if not results:

                    answer = FALLBACK_RESPONSE

                else:

                    answer = generate_answer(
                        user_question,
                        results
                    )

                st.markdown(answer)

                # Display retrieved source information
                if results:

                    with st.expander(
                        f"View retrieved sources ({len(results)})"
                    ):

                        for source in results:

                            st.markdown(
                                f"**Source ID:** {source['source_id']}"
                            )

                            st.write(
                                f"Semantic similarity: "
                                f"{source['score']:.4f}"
                            )

                            st.write(
                                f"BM25 score: "
                                f"{source['keyword_score']:.4f}"
                            )

                            st.text(source["text"])

                            st.divider()

                # Save conversation
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": results
                })

            except Exception as error:

                error_message = (
                    "The chatbot encountered an error. "
                    "Please try again."
                )

                st.error(error_message)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_message,
                    "sources": []
                })

                print(f"Chatbot error: {error}")
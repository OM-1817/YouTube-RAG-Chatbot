import os
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate

embeddings = OllamaEmbeddings(model="bge-m3")


def create_retriever(video_id):

    os.makedirs("vectors", exist_ok=True)

    index_path = os.path.join(
        "vectors",
        f"faiss_index_{video_id}"
    )
    if os.path.exists(index_path):

        print("Loading existing FAISS index...")
        vector_store = FAISS.load_local(
            index_path,
            embeddings,
            allow_dangerous_deserialization=True
        )

    else:

        print("Fetching transcript...")
        yt = YouTubeTranscriptApi()
        try:

            transcript_list = yt.fetch(video_id,languages=["en"])

            transcript = " ".join(chunk.text for chunk in transcript_list)

        except TranscriptsDisabled:
            raise Exception("No captions available for this video")

        print("Creating chunks...")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1500,
            chunk_overlap=300
        )
        
        chunks = splitter.create_documents([transcript])

        print("Creating FAISS index...")
        vector_store = FAISS.from_documents(
            chunks,
            embedding=embeddings
        )
        vector_store.save_local(index_path)
        print("FAISS index saved.")

    retriever=vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k":4,
            "fetch_k":20
            }
        )
    return retriever

prompt=PromptTemplate(
    template="""
      You are a helpful assistant.
      Answer ONLY from the provided transcript context.
      If the context is insufficient, just say you don't know.

      {context}
      Question: {question}
    """,
    input_variables = ['context', 'question']
)
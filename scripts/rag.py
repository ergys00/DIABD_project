import os
import glob
import pandas as pd
import numpy as np
import redis
from redis.commands.search.field import TextField, VectorField
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.commands.search.query import Query
from sentence_transformers import SentenceTransformer
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain.agents import create_agent
from langchain_core.tools import tool
import gradio as gr

REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = 6379
INPUT_DATA_PATH = "/app/shared_data/rag_ready_chunks"
INDEX_NAME = "idx:emails_vss"
DOC_PREFIX = "email:"
VECTOR_DIM = 768

print(f"Connecting to Redis at {REDIS_HOST}:{REDIS_PORT}...")
client = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=False)

embedder = SentenceTransformer('msmarco-distilbert-base-v4')

if 'HUGGINGFACEHUB_API_TOKEN' not in os.environ:
    os.environ['HUGGINGFACEHUB_API_TOKEN'] = ''


llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
    max_new_tokens=512,
    temperature=0.1,
)
chat_model = ChatHuggingFace(llm=llm)

def create_redis_index():
    try:
        client.ft(INDEX_NAME).info()
        return False
    except:
        print("Creating new index...")
        schema = (
            TextField("chunk_id"),
            TextField("sender"),
            TextField("subject"),
            TextField("rag_text"),
            VectorField(
                "embedding",
                "FLAT",
                {"TYPE": "FLOAT32", "DIM": VECTOR_DIM, "DISTANCE_METRIC": "COSINE"}
            ),
        )
        definition = IndexDefinition(prefix=[DOC_PREFIX], index_type=IndexType.HASH)
        client.ft(INDEX_NAME).create_index(fields=schema, definition=definition)
        return True

def load_data_from_spark():
    print(f"Looking for data in {INPUT_DATA_PATH}...")
    try:
        if not os.path.exists(INPUT_DATA_PATH):
            print(f"WAIT: Data path {INPUT_DATA_PATH} does not exist yet.")
            return

        df = pd.read_parquet(INPUT_DATA_PATH)
        print(f"Loaded {len(df)} rows from Spark output.")

        if create_redis_index():
            batch_size = 100
            print(f"{len(df)} chunks of the dataset")
            total_docs = 500

            for i in range(0, total_docs, batch_size):
                batch_df = df.iloc[i : i + batch_size]
                pipe = client.pipeline(transaction=False)

                for _, row in batch_df.iterrows():
                    text_content = str(row['rag_text'])
                    embedding = embedder.encode(text_content).astype(np.float32).tobytes()

                    doc = {
                        "chunk_id": str(row['chunk_id']),
                        "sender": str(row['sender']),
                        "subject": str(row['subject']),
                        "rag_text": text_content,
                        "embedding": embedding
                    }
                    key = f"{DOC_PREFIX}{row['chunk_id']}"

                    pipe.hset(key, mapping=doc)
                pipe.execute()
            client.save()
            print("Ingestion complete.")

    except Exception as e:
        print(f"Error loading data: {e}")

@tool
def search_emails(query: str) -> str:
    """Search through corporate emails for specific information, meetings, or deadlines."""
    try:
        query_embedding = embedder.encode(query).astype(np.float32).tobytes()

        base_query = f"*=>[KNN 3 @embedding $vec AS score]"
        redis_query = (
            Query(base_query)
            .return_fields("rag_text", "sender", "subject", "score")
            .sort_by("score")
            .dialect(2)
        )

        results = client.ft(INDEX_NAME).search(redis_query, query_params={"vec": query_embedding})

        if results.total == 0:
            return "No relevant emails found."

        output = f"Found {len(results.docs)} relevant emails:\n\n"
        for doc in results.docs:
            sender = doc.sender.decode('utf-8') if isinstance(doc.sender, bytes) else doc.sender
            subject = doc.subject.decode('utf-8') if isinstance(doc.subject, bytes) else doc.subject
            content = doc.rag_text.decode('utf-8') if isinstance(doc.rag_text, bytes) else doc.rag_text
            output += f"From: {sender}\nSubject: {subject}\nContent: {content[:300]}...\n---\n"
        return output
    except Exception as e:
        return f"Search Error: {str(e)}"

load_data_from_spark()

print("Initializing Agent...")

agent = create_agent(
    model=chat_model,
    tools=[search_emails],
    system_prompt="You are a helpful assistant with access to corporate emails"
)

def chat_interface(message, history):
    try:
        response = agent.invoke(
            {"messages": [{"role": "user", "content": message}]}
        )
        return response['messages'][-1].content
    except Exception as e:
        return f"Error: {str(e)}"

demo = gr.ChatInterface(
    fn=chat_interface,
    title="RAG Email Search System",
    description="Ask questions about corporate emails. The system will search through indexed emails to provide relevant information.",
    examples=[
        "Search for emails about meetings",
        "Find emails about project deadlines",
        "Show me emails from a specific sender",
        "What are the recent communications?"
    ],
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
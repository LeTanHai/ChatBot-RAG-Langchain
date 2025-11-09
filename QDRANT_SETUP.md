# Qdrant Vector Store Integration

This project now supports **Qdrant** as a vector store alongside ChromaDB. Qdrant provides better performance, scalability, and supports both local and cloud deployments.

## Installation

Install the required packages:

```bash
pip install -r requirements.txt
```

This will install:
- `qdrant-client>=1.7.0`
- `langchain-qdrant>=0.1.0`

## Configuration

Configure the vector store in your `.env` file:

### Option 1: Local Qdrant (Default, Recommended for Development)

```env
VECTOR_STORE_TYPE=qdrant
VECTOR_STORE_COLLECTION=medical_knowledge
QDRANT_PATH=./data/qdrant_db
```

### Option 2: Qdrant Cloud (Recommended for Production)

```env
VECTOR_STORE_TYPE=qdrant
VECTOR_STORE_COLLECTION=medical_knowledge
QDRANT_URL=https://your-cluster.cloud.qdrant.io:6333
QDRANT_API_KEY=your-api-key-here
```

### Option 3: In-Memory Qdrant (Testing Only)

```env
VECTOR_STORE_TYPE=qdrant
VECTOR_STORE_COLLECTION=medical_knowledge
QDRANT_LOCATION=:memory:
```

### Option 4: ChromaDB (Legacy)

```env
VECTOR_STORE_TYPE=chroma
VECTOR_STORE_COLLECTION=medical_knowledge
CHROMA_PERSIST_DIR=./data/chroma_db
```

## Usage

The system automatically uses the configured vector store. No code changes needed!

```python
from src.config import AppConfig
from src.services.initialization import initialize_agent_service

# Load configuration from .env
config = AppConfig.from_env()

# Initialize with automatic vector store selection
agent_service = initialize_agent_service(config)
```

## Programmatic Usage

You can also create vector stores programmatically:

```python
from src.rag.vector_store_factory import VectorStoreFactory
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings()

# Local Qdrant
vector_store = VectorStoreFactory.create_qdrant_local(
    collection_name="medical_knowledge",
    embedding_function=embeddings,
    path="./data/qdrant_db"
)

# Qdrant Cloud
vector_store = VectorStoreFactory.create_qdrant_cloud(
    collection_name="medical_knowledge",
    embedding_function=embeddings,
    url="https://your-cluster.cloud.qdrant.io:6333",
    api_key="your-api-key"
)

# In-Memory (Testing)
vector_store = VectorStoreFactory.create_qdrant_memory(
    collection_name="medical_knowledge",
    embedding_function=embeddings
)

# ChromaDB
vector_store = VectorStoreFactory.create_vector_store(
    store_type="chroma",
    collection_name="medical_knowledge",
    embedding_function=embeddings,
    persist_directory="./data/chroma_db"
)
```

## Setting Up Qdrant Cloud

1. **Sign up** at [Qdrant Cloud](https://cloud.qdrant.io/)
2. **Create a cluster** (free tier available)
3. **Get your credentials**:
   - Cluster URL: `https://xxx.cloud.qdrant.io:6333`
   - API Key: From cluster settings
4. **Add to `.env`**:
   ```env
   QDRANT_URL=https://xxx.cloud.qdrant.io:6333
   QDRANT_API_KEY=your-api-key
   ```

## Benefits of Qdrant

### Performance
- **Faster similarity search** than ChromaDB
- **Better scaling** for large collections
- **Optimized for production** workloads

### Features
- **Cloud and local** deployment options
- **Advanced filtering** capabilities
- **Real-time updates** and deletions
- **Better metadata handling**

### Ease of Use
- **Same interface** as ChromaDB (implements `IVectorStore`)
- **Drop-in replacement** - no code changes needed
- **Automatic collection** creation and management

## Migration from ChromaDB to Qdrant

To migrate existing data:

1. **Export from ChromaDB**:
```python
from src.rag.vector_store import ChromaVectorStore

chroma = ChromaVectorStore(persist_directory="./data/chroma_db")
results = chroma.similarity_search("", k=10000)  # Get all documents
```

2. **Import to Qdrant**:
```python
from src.rag.qdrant_vector_store import QdrantVectorStoreImpl

qdrant = QdrantVectorStoreImpl(path="./data/qdrant_db")
documents = [r['document'] for r in results]
metadatas = [r['metadata'] for r in results]
qdrant.add_documents(documents, metadatas)
```

3. **Update `.env`**:
```env
VECTOR_STORE_TYPE=qdrant
```

## Troubleshooting

### "Collection not found"
- Collections are created automatically on first use
- Check your collection name matches in `.env`

### "Connection refused"
- For Qdrant Cloud: Verify URL and API key
- For local: Ensure `QDRANT_PATH` directory is writable

### "Dimension mismatch"
- Ensure you're using the same embedding model
- Default is 1536 for OpenAI `text-embedding-ada-002`
- Use 1536 for `text-embedding-3-small` too

### Performance Issues
- Use Qdrant Cloud for production workloads
- Local Qdrant is great for development
- Avoid in-memory mode for large collections

## Architecture

```
┌─────────────────────────────────────┐
│      VectorStoreFactory             │
│  (Creates vector store instances)   │
└──────────────┬──────────────────────┘
               │
       ┌───────┴────────┐
       │                │
┌──────▼──────┐  ┌──────▼──────────┐
│  ChromaDB   │  │     Qdrant      │
│ VectorStore │  │  VectorStore    │
└──────┬──────┘  └──────┬──────────┘
       │                │
       └────────┬────────┘
                │
        ┌───────▼────────┐
        │  IVectorStore  │
        │   (Interface)  │
        └────────────────┘
```

Both implementations follow the same `IVectorStore` interface, making them interchangeable.

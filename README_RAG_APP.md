o# Cook County Ordinance RAG Application

A Retrieval-Augmented Generation (RAG) application for exploring and querying Cook County ordinances with citations.

## Architecture

```
Data Pipeline:
  Chapter TXT Files → Segments/Chunks → Embeddings (SentenceTransformers) → Qdrant Vector DB
  
Query Pipeline:
  User Query → Embed Query → Vector Search (Qdrant) → Retrieve Segments → Format Context → Ollama LLM → Answer with Citations
  
UI: Streamlit Multi-page App
```

## Tech Stack

- **Vector Database**: Qdrant (in-memory, fast semantic search)
- **Embeddings**: SentenceTransformers (`all-MiniLM-L6-v2` - lightweight & efficient)
- **LLM**: Ollama with Llama 3.2 (local, no API costs)
- **Framework**: LangChain for RAG orchestration
- **UI**: Streamlit for interactive web interface
- **Graph**: NetworkX for hierarchy relationships

## Setup & Installation

### 1. Prerequisites
- Python 3.8+
- Ollama installed and running locally (https://ollama.ai)

### 2. Install Dependencies

```bash
cd c:\Users\pritamgajbhiye\Documents\MunicodeRAG

# Install all required packages
pip install -r requirements.txt

# Or install manually:
pip install qdrant-client langchain langchain-community sentence-transformers \
    networkx ollama streamlit pandas
```

### 3. Download Llama 3.2 Model

In a terminal, start Ollama and download the model:

```bash
# Start Ollama service
ollama serve

# In another terminal, pull the model
ollama pull llama2
# or for newer model:
ollama pull llama3.2
```

Keep the `ollama serve` running in the background for the application to work.

## Build RAG Components

### Run the RAG Application Notebook

Execute `RAGApplication.ipynb` in Jupyter to build all RAG components:

```bash
jupyter notebook RAGApplication.ipynb
```

The notebook will:
1. ✓ Load chapter hierarchies and content
2. ✓ Create segments/chunks from sections with metadata
3. ✓ Setup embeddings (SentenceTransformers)
4. ✓ Build Qdrant vector database (~500 segments)
5. ✓ Configure Ollama LLM integration
6. ✓ Create hierarchy explorer modules
7. ✓ Save all components to `rag_components.pkl`

**Expected output:** `rag_components.pkl` (~50MB)

## Run the Streamlit Application

Once `rag_components.pkl` is created, start the Streamlit app:

```bash
streamlit run app.py
```

This will open a local web interface at `http://localhost:8501`

## Application Features

### 1. 🏠 Home
- Dashboard with statistics
- Technology stack overview
- Quick start guide

### 2. 📚 Explore Hierarchy
- Browse chapters and articles
- View section hierarchies
- Filter by chapter
- See structure and organization

### 3. 👥 Officials & Info
- Cook County official information
- Ordinance metadata
- Chapter statistics
- Overview table

### 4. ❓ Ask Questions
- **Natural Language Queries**: Ask questions in plain English
- **Vector Search**: Semantic matching for relevant sections
- **AI Answers**: Powered by Llama 3.2 via Ollama
- **Source Citations**: Every answer includes:
  - Exact section number and name
  - Hierarchy path (Chapter → Article → Section)
  - Relevance score
  - Full text excerpt
  - Related sections

## Example Queries

```
- "What are the penalties for violating this ordinance?"
- "What does Section 1-1 cover?"
- "How do zoning regulations work in Cook County?"
- "Show me all sections related to environmental protection"
- "What is the definition of a subdivision?"
- "Who can appeal this decision?"
```

## Data Files Reference

| File | Purpose |
|------|---------|
| `chapter_hierarchies.json` | Hierarchical structure (Chapter → Article → Division → Section) |
| `section_cross_references.json` | Cross-references between sections |
| `chapter_*_content.txt` | Raw ordinance text for each chapter |
| `scraped_main_and_supplement.json` | Main ordinance info and supplement history |
| `rag_components.pkl` | Serialized RAG components (embeddings, Qdrant, functions) |

## Key Components & Functions

### RAGApplication.ipynb

1. **load_data()** - Load all JSON files and content
2. **build_segments()** - Create chunks from hierarchies with metadata
3. **embed_and_store_segments()** - Store embeddings in Qdrant
4. **retrieve_segments()** - Vector search for relevant sections
5. **format_context()** - Prepare context for LLM
6. **generate_answer_with_llm()** - Get answer from Ollama
7. **answer_question()** - Complete RAG pipeline
8. **get_chapter_summary()** - Extract chapter info
9. **build_hierarchy_tree()** - Create tree for UI

### app.py

**Pages:**
- Home: Overview and stats
- Explore Hierarchy: Browse ordinances
- Officials & Info: General information
- Ask Questions: Main RAG interface

## Performance Notes

- **Embedding Time**: ~10 seconds for ~500 segments
- **Query Time**: 
  - Vector search: <100ms
  - LLM generation: 2-5 seconds (depends on model size)
  - Total: ~3-5 seconds per query
- **Memory Usage**: ~300MB (Qdrant in-memory + embeddings)

## Troubleshooting

### Ollama Not Running
```
Error: "Ollama not reachable"
Solution: Start Ollama with `ollama serve` in a separate terminal
```

### Missing rag_components.pkl
```
Error: "rag_components.pkl not found"
Solution: Run RAGApplication.ipynb to generate it
```

### Slow Performance
- Reduce number of retrieved segments in `answer_question(top_k=3)` instead of 5
- Use a smaller Ollama model (e.g., `mistral` instead of `llama2`)

### Low Quality Answers
- Try rephrasing your question more specifically
- Check retrieved sections to ensure they're relevant
- Fine-tune the embedding model or increase top_k results

## Future Enhancements

1. **Multi-hop Reasoning**: Chain references for deeper insights
2. **Conversation History**: Remember context across queries
3. **Fine-tuning**: Train embeddings on ordinance-specific terms
4. **Graph Traversal**: Use hierarchy for structured reasoning
5. **Feedback Loop**: Learn from user interactions
6. **Export**: Download answers with full citations
7. **Docker**: Containerize for easy deployment

## File Structure

```
MunicodeRAG/
├── chapter_*_content.txt              # Raw ordinance text (23 files)
├── chapter_hierarchies.json           # Hierarchical structure
├── section_cross_references.json      # Cross-refs between sections
├── scraped_main_and_supplement.json   # Main info + supplement
├── RAGApplication.ipynb               # Build RAG components
├── app.py                             # Streamlit app
├── rag_components.pkl                 # Serialized RAG (generated)
├── hierarchical_document_graph.html   # Hierarchy visualization
├── README_RAG_APP.md                  # This file
└── requirements.txt                   # Python dependencies
```

## License & Attribution

This application uses:
- Cook County ordinance data from Municode
- Ollama for local LLM inference
- Qdrant for vector search
- Streamlit for UI

## Support

For issues or questions, check:
1. Ollama is running (`ollama serve`)
2. All dependencies are installed (`pip list`)
3. rag_components.pkl exists in the working directory
4. Python version is 3.8+

---

**Created**: April 2026
**Technology**: RAG + Vector DB + Local LLM
**Status**: Working prototype ready for testing

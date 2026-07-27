# Cook County MUnicode RAG Assistant

A GraphRAG-powered application for searching, navigating, and interpreting Cook County's Municipal Code of Ordinances.

## Overview

This project addresses the challenges of legal document navigation by combining:
- **Hierarchical Structure Parsing**: Handles Chapter → Article → Division → Section organization
- **Graph-Based Relationships**: Captures cross-references and dependencies
- **Retrieval-Augmented Generation**: Provides contextual, AI-powered responses
- **Multi-User Interface**: Tailored experiences for residents, contractors, lawyers, and county staff

## Features

- **Intelligent Search**: Natural language queries with legal context awareness
- **Cross-Reference Navigation**: Follow related sections and dependencies
- **AI Interpretation**: Explain complex legal language in plain terms
- **Hierarchical Browsing**: Navigate the ordinance structure like a tree
- **Citation Support**: Generate proper legal citations

## Architecture

```
Data Sources → Parser → Graph Builder → Vector Store → RAG Engine → Web App
     ↓           ↓           ↓            ↓            ↓           ↓
   PDF/Web   Structure   Knowledge    Embeddings   Retrieval   Streamlit
   Scraping  Extraction   Graph       Database     + Context   Interface
```

## Quick Start

1. **Setup Environment**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Configure API Keys**
   ```bash
   export OPENAI_API_KEY="your-key-here"
   ```

3. **Run Data Processing**
   ```python
   # In Jupyter notebook or Python script
   from ordinance_parser import OrdinanceParser
   from graph_builder import OrdinanceGraph
   from rag_system import GraphRAG

   # Parse ordinances
   parser = OrdinanceParser()
   parsed_data = parser.parse_text(ordinance_text)

   # Build graph
   graph = OrdinanceGraph()
   graph.build_from_parsed_structure(parsed_data)

   # Initialize RAG
   rag = GraphRAG(graph, openai_api_key)
   rag.build_vectorstore()
   ```

4. **Launch Application**
   ```bash
   streamlit run app.py
   ```

## Data Sources

- **Primary**: Cook County Municode website (https://library.municode.com/il/cook_county)
- **Alternative**: Downloaded PDF files (if text-extractable)
- **Updates**: Automated scraping for ordinance amendments

## User Types & Use Cases

### Residents
- "Do I need a permit for a home addition?"
- "What are the noise ordinances in my neighborhood?"

### Contractors/Businesses
- "Building code requirements for commercial construction"
- "Zoning regulations for retail spaces"

### Lawyers
- "Cross-references to environmental regulations"
- "Precedent cases related to Section X"

### County Staff
- "Bulk analysis of code compliance"
- "Update tracking for ordinance changes"

## Technical Details

### Graph Structure
- **Nodes**: Chapters, Articles, Divisions, Sections
- **Edges**: contains, references, related
- **Traversal**: Hierarchical navigation + cross-reference following

### Chunking Strategy
- **Base Chunks**: Individual sections
- **Context Chunks**: Include parent hierarchy + related sections
- **Metadata**: Structural information for filtering

### Retrieval
- **Vector Search**: Semantic similarity
- **Graph Enhancement**: Add contextual relationships
- **Re-ranking**: Combine relevance scores

## Development Roadmap

- [ ] Phase 1: Data acquisition and parsing
- [ ] Phase 2: Graph construction and validation
- [ ] Phase 3: Basic RAG implementation
- [ ] Phase 4: Web application development
- [ ] Phase 5: User testing and refinements
- [ ] Phase 6: Production deployment

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Cook County for providing public access to ordinances
- Municode for the structured legal document platform
- OpenAI for LLM capabilities
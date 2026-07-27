"""
Cook County Ordinance Explorer - Streamlit UI
============================================
A polished interface for browsing Cook County ordinance structure and source metadata.
"""

import json
import pickle
from pathlib import Path
from typing import Dict, List

import plotly.graph_objects as go
import streamlit as st
from streamlit_agraph import agraph, Node, Edge, Config
import textwrap

# Configure page
st.set_page_config(
    page_title="Cook County Ordinances",
    page_icon="📋",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .header-style {
        font-size: 2.7rem;
        font-weight: 800;
        color: #0d3b66;
        text-align: center;
        margin-bottom: 0.35rem;
    }
    .subheader-style {
        font-size: 1.05rem;
        color: #4b5968;
        text-align: center;
        margin-bottom: 1.75rem;
    }
    .card {
        background: linear-gradient(135deg, #ffffff 0%, #f2f7fc 100%);
        border: 1px solid #d9e4f5;
        border-radius: 20px;
        padding: 1.4rem;
        box-shadow: 0 12px 30px rgba(11, 44, 79, 0.08);
        margin-bottom: 1.3rem;
    }
    .card-title {
        font-size: 1.2rem;
        font-weight: 700;
        color: #112b45;
        margin-bottom: 0.85rem;
    }
    .badge {
        display: inline-block;
        background-color: #e5f1ff;
        color: #1f4d7a;
        padding: 0.35rem 0.8rem;
        border-radius: 999px;
        font-size: 0.9rem;
        margin-right: 0.45rem;
        margin-bottom: 0.55rem;
    }
    .highlight-box {
        background-color: #eef7f0;
        border-left: 4px solid #2b8c67;
        border-radius: 12px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .graph-card {
        padding: 1rem;
        border-radius: 20px;
        background: #ffffff;
        border: 1px solid #d9e4f5;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Data loaders
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_json_data(filename: str) -> Dict:
    path = Path(filename)
    if not path.exists():
        return {}
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

@st.cache_data(show_spinner=False)
def load_chapters() -> Dict:
    return load_json_data('chapter_hierarchies.json')

chapter_hierarchies = load_chapters()

@st.cache_data(show_spinner=False)
def load_rag_components() -> Dict:
    path = Path('rag_components.pkl')
    if not path.exists():
        return {}
    with open(path, 'rb') as f:
        return pickle.load(f)

@st.cache_resource(show_spinner=False)
def load_rag_system() -> Dict:
    rag_components = load_rag_components()
    if not rag_components:
        return {}

    from sentence_transformers import SentenceTransformer
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, VectorParams, PointStruct
    import ollama

    embedding_model = SentenceTransformer(rag_components['embedding_model_name'])
    qdrant_client = QdrantClient(":memory:")
    collection_name = "cook_county_ordinances"

    # Create the collection once
    qdrant_client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=384, distance=Distance.COSINE)
    )

    points = []
    for i, (segment, embedding) in enumerate(zip(rag_components['segments'], rag_components['embeddings'])):
        points.append(
            PointStruct(
                id=i,
                vector=embedding,
                payload={
                    'chapter': segment['chapter'],
                    'section': segment['section'],
                    'content': segment['content'],
                    'type': segment['type'],
                    'full_hierarchy': segment.get('full_hierarchy', ''),
                    'cross_refs': segment.get('cross_refs', []),
                    'hierarchy': segment.get('hierarchy', {})
                }
            )
        )

    qdrant_client.upsert(collection_name=collection_name, points=points)

    def retrieve_relevant_segments(query: str, top_k: int = 3):
        query_embedding = embedding_model.encode([query])[0].tolist()
        search_results = qdrant_client.query_points(
            collection_name=collection_name,
            query=query_embedding,
            limit=top_k
        ).points
        results = []
        for hit in search_results:
            results.append({
                'score': hit.score,
                'chapter': hit.payload['chapter'],
                'section': hit.payload['section'],
                'content': hit.payload['content'],
                'type': hit.payload['type'],
                'full_hierarchy': hit.payload.get('full_hierarchy', ''),
                'cross_refs': hit.payload.get('cross_refs', []),
                'hierarchy': hit.payload.get('hierarchy', {})
            })
        return results

    def generate_answer_with_ollama(query: str, context_segments):
        context = "\n\n---\n\n".join([
            f"Source {idx + 1}: {seg['full_hierarchy']}\n{seg['content'][:600]}"
            for idx, seg in enumerate(context_segments)
        ])
        prompt = f"""
You are a precise, factual assistant for Cook County ordinances.

Instructions:
1. Answer ONLY using the provided context.
2. Do NOT invent or guess information that is not present.
3. If the context contains plain-text table-like content, preserve it exactly and interpret the values as shown.
4. If the context includes the word EXAPND or formatted rows, treat it as table data and do not alter values.
5. If the answer cannot be found in the context, say: 'I do not have enough information in the provided context.'
6. Reference the source section when possible.

Context from relevant sections:
{context}

Question: {query}

Answer carefully and concisely based only on the information above.
"""
        try:
            response = ollama.chat(
                model='llama3.2',
                messages=[
                    {'role': 'system', 'content': 'You are a factual assistant for ordinance content. Answer only from the context.'},
                    {'role': 'user', 'content': prompt}
                ]
            )
            return response['message']['content']
        except Exception as e:
            return f"Error generating answer: {str(e)}"

    def ask_question(query: str, top_k: int = 3):
        relevant_segments = retrieve_relevant_segments(query, top_k)
        answer = generate_answer_with_ollama(query, relevant_segments)
        return {
            'query': query,
            'answer': answer,
            'sources': relevant_segments
        }

    return {
        'ask_question': ask_question
    }

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def get_section_text(section: Dict) -> str:
    return f"{section['label']}: {section.get('name', 'Untitled')}"

def wrap_label(text: str, width: int = 28) -> str:
    return "\n".join(textwrap.wrap(text, width=width))


def get_node_label(prefix: str, label: str, name: str) -> str:
    title = f"{label}: {name}" if name else label
    return f"{prefix} | {title}" if prefix != 'PART 1' else title


def get_section_text(section: Dict) -> str:
    return f"{section.get('label', '')}: {section.get('name', 'Untitled')}"


def build_chapter_tree(chapter: Dict, chapter_num: str) -> Dict:
    chapter_label = chapter.get('chapter', {}).get('label', f'Chapter {chapter_num}')
    chapter_name = chapter.get('chapter', {}).get('name', '')

    root = {
        'id': f'chapter_{chapter_num}',
        'label': f'{chapter_label}: {chapter_name}',
        'type': 'chapter',
        'children': []
    }

    for section in chapter.get('sections', []):
        root['children'].append({
            'id': f"{root['id']}_section_{section.get('label', '')}",
            'label': get_section_text(section),
            'type': 'section',
            'children': []
        })

    for a_idx, article in enumerate(chapter.get('articles', [])):
        article_node = {
            'id': f"{root['id']}_article_{a_idx}",
            'label': f"{article.get('label', '')}: {article.get('name', 'Untitled')}",
            'type': 'article',
            'children': []
        }

        for section in article.get('sections', []):
            article_node['children'].append({
                'id': f"{article_node['id']}_section_{section.get('label', '')}",
                'label': get_section_text(section),
                'type': 'section',
                'children': []
            })

        for d_idx, division in enumerate(article.get('divisions', [])):
            division_node = {
                'id': f"{article_node['id']}_division_{d_idx}",
                'label': f"{division.get('label', '')}: {division.get('name', 'Untitled')}",
                'type': 'division',
                'children': []
            }

            for section in division.get('sections', []):
                division_node['children'].append({
                    'id': f"{division_node['id']}_section_{section.get('label', '')}",
                    'label': get_section_text(section),
                    'type': 'section',
                    'children': []
                })

            for s_idx, subdivision in enumerate(division.get('subdivisions', [])):
                subdivision_node = {
                    'id': f"{division_node['id']}_subdivision_{s_idx}",
                    'label': f"{subdivision.get('label', '')}: {subdivision.get('name', 'Untitled')}",
                    'type': 'subdivision',
                    'children': []
                }

                for section in subdivision.get('sections', []):
                    subdivision_node['children'].append({
                        'id': f"{subdivision_node['id']}_section_{section.get('label', '')}",
                        'label': get_section_text(section),
                        'type': 'section',
                        'children': []
                    })

                division_node['children'].append(subdivision_node)

            article_node['children'].append(division_node)

        root['children'].append(article_node)

    return root


def get_node_color(node_type: str) -> str:
    colors = {
        "chapter": "#0d3b66",
        "article": "#2b8c67",
        "division": "#f4a261",
        "subdivision": "#7b2cbf",
        "section": "#6c757d"
    }
    return colors.get(node_type, "#4f6d8e")


def build_agraph_nodes_edges(tree: Dict, expanded_ids: List[str]):
    nodes = []
    edges = []

    def recurse(node, parent_id=None, depth=0):
        node_id = node["id"]
        has_children = len(node.get("children", [])) > 0
        is_expanded = node_id in expanded_ids

        label = wrap_label(node["label"], width=30)
        if has_children:
            label = f"{'▼' if is_expanded else '▶'} {label}"

        nodes.append(
            Node(
                id=node_id,
                label=label,
                size=28 if depth == 0 else 22,
                color=get_node_color(node["type"]),
                shape="box",
                font={
                    "size": 18 if depth == 0 else 15,
                    "color": "white",
                    "face": "arial",
                    "multi": True
                },
                margin=12,
                widthConstraint={
                    "minimum": 160,
                    "maximum": 320
                }
            )
        )

        if parent_id:
            edges.append(
                Edge(
                    source=parent_id,
                    target=node_id
                )
            )

        if depth == 0 or is_expanded:
            for child in node.get("children", []):
                recurse(child, node_id, depth + 1)

    recurse(tree)
    return nodes, edges


def find_node_by_id(tree: Dict, node_id: str):
    if tree["id"] == node_id:
        return tree

    for child in tree.get("children", []):
        found = find_node_by_id(child, node_id)
        if found:
            return found

    return None


def count_tree_items(tree: Dict):
    counts = {
        "article": 0,
        "division": 0,
        "subdivision": 0,
        "section": 0
    }

    def recurse(node):
        node_type = node.get("type")
        if node_type in counts:
            counts[node_type] += 1

        for child in node.get("children", []):
            recurse(child)

    recurse(tree)
    return counts


def _collect_nodes(node: Dict, max_depth: int = None, depth: int = 0) -> List[Dict]:
    nodes = []
    if max_depth is None or depth <= max_depth:
        nodes.append(node)
    for child in node['children']:
        nodes.extend(_collect_nodes(child, max_depth, depth + 1))
    return nodes


def find_node_by_id(node: Dict, node_id: str) -> Dict:
    if node['id'] == node_id:
        return node
    for child in node['children']:
        found = find_node_by_id(child, node_id)
        if found:
            return found
    return None


def get_visible_tree(root: Dict, expanded_ids: List[str]) -> Dict:
    visible = {}

    def recurse(node: Dict):
        visible[node['id']] = node
        if node['id'] == root['id'] or node['id'] in expanded_ids:
            for child in node['children']:
                recurse(child)

    recurse(root)
    return visible


def build_mindmap_positions(root: Dict, visible_ids: List[str]):
    positions = {}
    edges = []
    current_y = 0

    def traverse(node: Dict, depth: int):
        nonlocal current_y
        if node['id'] not in visible_ids:
            return None

        visible_children = [child for child in node['children'] if child['id'] in visible_ids]
        if not visible_children:
            positions[node['id']] = (depth, current_y)
            current_y += 1
            return positions[node['id']][1]

        child_ys = []
        for child in visible_children:
            child_y = traverse(child, depth + 1)
            edges.append((node['id'], child['id']))
            child_ys.append(child_y)

        positions[node['id']] = (depth, sum(child_ys) / len(child_ys))
        return positions[node['id']][1]

    traverse(root, 0)
    return positions, edges


def build_mindmap_figure(root: Dict, visible_nodes: Dict) -> go.Figure:
    visible_ids = list(visible_nodes.keys())
    positions, edges = build_mindmap_positions(root, visible_ids)
    label_map = {node_id: visible_nodes[node_id]['label'] for node_id in visible_ids}

    edge_x = []
    edge_y = []
    for parent_id, child_id in edges:
        x0, y0 = positions[parent_id]
        x1, y1 = positions[child_id]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    node_x = []
    node_y = []
    node_text = []
    node_color = []
    node_sizes = []

    for node_id, (x, y) in positions.items():
        node_x.append(x)
        node_y.append(y)
        node_text.append(label_map[node_id])
        depth = x
        node_color.append('#0d3b66' if depth == 0 else '#4f6d8e')
        node_sizes.append(18 if depth == 0 else 14)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode='lines',
            line=dict(color='#8aa4c6', width=1.6),
            hoverinfo='none',
            line_shape='spline',
        )
    )
    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode='markers+text',
            marker=dict(size=node_sizes, color=node_color, line=dict(width=2, color='#ffffff')),
            text=node_text,
            textposition='middle right',
            textfont=dict(size=11),
            hovertemplate='%{text}<extra></extra>',
        )
    )

    fig.update_layout(
        height=760,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False, autorange='reversed'),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
    )
    return fig


def render_chapter_browser(chapter_hierarchies: Dict) -> None:
    for chapter_num in sorted(chapter_hierarchies.keys(), key=lambda x: int(x)):
        chapter_data = chapter_hierarchies[chapter_num]
        chapter_title = chapter_data['chapter'].get('name', 'Untitled Chapter')
        with st.expander(f"Chapter {chapter_num}: {chapter_title}"):
            if chapter_data.get('sections'):
                st.markdown('**Chapter sections**')
                for section in chapter_data['sections'][:8]:
                    st.markdown(f'- {get_section_text(section)}')
                if len(chapter_data['sections']) > 8:
                    st.markdown(f'- ...and {len(chapter_data["sections"]) - 8} more chapter sections')
            if chapter_data.get('articles'):
                for article in chapter_data['articles']:
                    with st.expander(f"{article['label']}: {article.get('name', 'Untitled')}", expanded=False):
                        if article.get('sections'):
                            st.markdown(f"**Sections ({len(article['sections'])})**")
                            for section in article['sections'][:10]:
                                st.markdown(f'- {get_section_text(section)}')
                            if len(article['sections']) > 10:
                                st.markdown(f'- ...and {len(article["sections"]) - 10} more sections')
                        if article.get('divisions'):
                            st.markdown(f"**Divisions ({len(article['divisions'])})**")
                            for division in article['divisions']:
                                st.markdown(f'- {division["label"]}: {division.get("name", "Untitled")}')


# -----------------------------------------------------------------------------
# Page header
# -----------------------------------------------------------------------------
st.markdown('<div class="header-style">📋 Cook County Ordinances Explorer</div>', unsafe_allow_html=True)
st.markdown('<div class="subheader-style">Browse ordinance structure with an interactive mind map and question-answer capabilities.</div>', unsafe_allow_html=True)

page = st.sidebar.radio(
    'Navigate to',
    ['🏠 Home', '📚 Explore Hierarchy', '❓ Ask Questions'],
    index=0,
)

# -----------------------------------------------------------------------------
# Home page
# -----------------------------------------------------------------------------
if page == '🏠 Home':
    left, right = st.columns([1.7, 1])

    with left:
        st.markdown("""
<div class="card">
<div class="card-title">About this project</div>
<p>
This interface helps you explore Cook County ordinances through a clean,
hierarchical view of chapters, articles, divisions, and subdivisions.
It is intended as a visual navigator for the ordinance code, with future
natural language question answering planned.
</p>
<div class="badge">Hierarchy exploration</div>
<div class="badge">Legal structure</div>
<div class="badge">Ask Questions</div>
</div>
""", unsafe_allow_html=True)

    with right:
        st.markdown("""
<div class="card">
<div class="card-title">Ordinance details</div>
<p><strong>Adopted:</strong> July 12, 2006</p>
<p><strong>Published:</strong> 2006 by Order of the County Board</p>
<p><strong>Current version:</strong> 10/24/2025 Supplement 62</p>
<p><strong>Document:</strong> Cook County Code of Ordinances</p>
</div>
""", unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("""
<div class="card">
<div class="card-title">What is an ordinance document?</div>
<p>
An ordinance document is the complete codified set of local laws and
regulations adopted by the county board. It defines how the county
governs public safety, land use, licensing, enforcement, and county
operations.
</p>
</div>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Explore Hierarchy page
# -----------------------------------------------------------------------------
elif page == '📚 Explore Hierarchy':
    st.markdown("""
        <div class="card">
            <div class="card-title">Interactive Chapter-wise Mind Map</div>
            <p>
                Select a chapter and click any node inside the map to expand or collapse it.
                The hierarchy follows:
                <strong>Chapter → Article → Division → Subdivision → Section</strong>.
                Some branches may skip levels and go directly to sections.
            </p>
        </div>
        """, unsafe_allow_html=True)

    if not chapter_hierarchies:
        st.warning(
            "No hierarchy data found. Make sure `chapter_hierarchies.json` is in the same folder as `app.py`."
        )
        st.stop()

    selected_chapter = st.selectbox(
        "Select a chapter",
        options=sorted(chapter_hierarchies.keys(), key=lambda x: int(x)),
        format_func=lambda x: (
            f'{chapter_hierarchies[x]["chapter"].get("label", f"Chapter {x}")}: '
            f'{chapter_hierarchies[x]["chapter"].get("name", "Untitled")}'
        )
    )

    tree = build_chapter_tree(
        chapter_hierarchies[selected_chapter],
        selected_chapter
    )

    chapter_state_key = f"expanded_nodes_{selected_chapter}"

    if chapter_state_key not in st.session_state:
        st.session_state[chapter_state_key] = [tree["id"]]

    expanded_ids = st.session_state[chapter_state_key]

    counts = count_tree_items(tree)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Articles", counts["article"])
    c2.metric("Divisions", counts["division"])
    c3.metric("Subdivisions", counts["subdivision"])
    c4.metric("Sections", counts["section"])

    st.markdown("### Mind Map")

    col1, col2, col3 = st.columns([1, 1, 4])

    with col1:
        if st.button("Expand root"):
            st.session_state[chapter_state_key] = [tree["id"]]
            st.rerun()

    with col2:
        if st.button("Reset map"):
            st.session_state[chapter_state_key] = [tree["id"]]
            st.rerun()

    nodes, edges = build_agraph_nodes_edges(tree, expanded_ids)

    config = Config(
    width="100%",
    height=850,
    directed=True,
    hierarchical=True,
    physics=False,
    nodeHighlightBehavior=True,
    highlightColor="#F7A7A6",
    collapsible=False
    )

    config.hierarchicalDirection = "RL"

    selected_node = agraph(
        nodes=nodes,
        edges=edges,
        config=config
    )

    if selected_node:
        clicked_node = find_node_by_id(tree, selected_node)

        if clicked_node and clicked_node.get("children"):
            if selected_node in st.session_state[chapter_state_key]:
                if selected_node != tree["id"]:
                    st.session_state[chapter_state_key].remove(selected_node)
            else:
                st.session_state[chapter_state_key].append(selected_node)

            st.rerun()

# -----------------------------------------------------------------------------
# Ask Questions placeholder page
# -----------------------------------------------------------------------------
elif page == '❓ Ask Questions':
    st.markdown("""
        <div class="card">
            <div class="card-title">Ask a question</div>
            <p>
                This section is the future entry point for the RAG-powered ordinance Q&A system.
                The notebook pipeline currently builds embeddings and prepares the retrieval/LLM workflow.
            </p>
            <p>
                To enable live answers, make sure the notebook pipeline has been executed, the embedding model is available,
                and the Ollama model server is running.
            </p>
        </div>
        """, unsafe_allow_html=True)

    rag_system = load_rag_system()
    if not rag_system:
        st.warning(
            'RAG components are not available. Run the notebook pipeline to create `rag_components.pkl` and restart the app.'
        )
        st.stop()

    user_query = st.text_area(
        'Ask a question about the ordinance',
        placeholder='What chapter covers zoning and land use?\nWhich section defines permit requirements?\nWhere are noise control rules described?',
        height=150,
    )

    if user_query:
        with st.spinner('Finding relevant ordinance content...'):
            result = rag_system['ask_question'](user_query)

        st.markdown('### Answer')
        st.write(result['answer'])

        st.markdown('### Sources')
        for i, source in enumerate(result['sources'], 1):
            with st.expander(f"Source {i}: {source['full_hierarchy']} (Score: {source['score']:.3f})"):
                st.write(source['content'][:1000] + '...' if len(source['content']) > 1000 else source['content'])


# -----------------------------------------------------------------------------
# Footer
# -----------------------------------------------------------------------------
st.markdown('---')
st.markdown(
    """
    <div style="text-align: center; color: #7f7f7f; font-size: 0.9rem;">
        Cook County Ordinance Explorer | Visual hierarchy discovery and Q&A.
    </div>
    """,
    unsafe_allow_html=True,
)

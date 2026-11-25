import faiss
import numpy as np
import re
from PyPDF2 import PdfReader
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:  # LangChain versions before the splitters package was extracted
    from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from src.ranking import apply_rank_based_weighting
from src.retrieval import rank_candidates

# Initialize semantic embedding model
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

# Common scientific paper section headers
SECTION_PATTERNS = [
    r'^\s*abstract\s*$',
    r'^\s*introduction\s*$',
    r'^\s*background\s*$',
    r'^\s*related\s+work\s*$',
    r'^\s*literature\s+review\s*$',
    r'^\s*methodology\s*$',
    r'^\s*methods\s*$',
    r'^\s*materials\s+and\s+methods\s*$',
    r'^\s*experimental\s+setup\s*$',
    r'^\s*results\s*$',
    r'^\s*findings\s*$',
    r'^\s*results\s+and\s+discussion\s*$',
    r'^\s*discussion\s*$',
    r'^\s*conclusion\s*$',
    r'^\s*conclusions\s*$',
    r'^\s*future\s+work\s*$',
    r'^\s*references\s*$',
    r'^\s*bibliography\s*$',
    r'^\s*acknowledgments?\s*$',
    r'^\s*appendix\s*$',
]

def extract_text_from_pdf(uploaded_file):
    """Extract text from PDF with page information"""
    reader = PdfReader(uploaded_file)
    text = ""
    for page_num, page in enumerate(reader.pages):
        page_text = page.extract_text()
        text += f"\n[PAGE {page_num + 1}]\n{page_text}"
    return text

def detect_sections(text):
    """Detect scientific paper sections in the text"""
    lines = text.split('\n')
    sections = []
    current_section = {'name': 'Header', 'start_line': 0, 'content': ''}
    
    for i, line in enumerate(lines):
        line_lower = line.lower().strip()
        
        # Check if line matches any section pattern
        is_section_header = False
        for pattern in SECTION_PATTERNS:
            if re.match(pattern, line_lower, re.IGNORECASE):
                # Save previous section
                if current_section['content'].strip():
                    sections.append(current_section)
                
                # Start new section
                current_section = {
                    'name': line.strip().title(),
                    'start_line': i,
                    'content': ''
                }
                is_section_header = True
                break
        
        if not is_section_header:
            current_section['content'] += line + '\n'
    
    # Add the last section
    if current_section['content'].strip():
        sections.append(current_section)
    
    return sections

def chunk_text_with_sections(text, chunk_size=500, chunk_overlap=100):
    """Chunk text while preserving section information"""
    sections = detect_sections(text)
    chunked_data = []
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, 
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    
    for section in sections:
        section_chunks = splitter.split_text(section['content'])
        for chunk in section_chunks:
            if chunk.strip():  # Only add non-empty chunks
                chunked_data.append({
                    'text': chunk,
                    'section': section['name'],
                    'section_start': section['start_line']
                })
    
    return chunked_data

def embed_chunks(chunked_data):
    """Create semantic embeddings using sentence-transformers"""
    texts = [item['text'] for item in chunked_data]
    
    # Generate embeddings
    embeddings = embedding_model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    embeddings = embeddings.astype('float32')
    
    # Create FAISS index
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)  # Inner product for cosine similarity
    
    # Normalize embeddings for cosine similarity
    faiss.normalize_L2(embeddings)
    index.add(embeddings)
    
    return index, embeddings

def _dense_ranked(query, chunked_data, index, section_filter=None):
    """Full dense ranking over the section-filtered pool, best first.

    Returns the candidate chunks in their original order and the ranked
    (chunk, cosine) pairs. The two lists share chunk objects so BM25 and
    dense fusion can match them by identity.
    """
    if section_filter and section_filter != "All Sections":
        filtered_indices = [i for i, item in enumerate(chunked_data) if item['section'] == section_filter]
        if not filtered_indices:
            return [], []
        filtered_embeddings = np.array([index.reconstruct(i) for i in filtered_indices])
        temp_index = faiss.IndexFlatIP(filtered_embeddings.shape[1])
        temp_index.add(filtered_embeddings)
        query_embedding = embedding_model.encode([query], convert_to_numpy=True).astype('float32')
        faiss.normalize_L2(query_embedding)
        distances, indices = temp_index.search(query_embedding, len(filtered_indices))
        candidates = [chunked_data[i] for i in filtered_indices]
        ranked = [
            (candidates[int(idx)], float(score))
            for score, idx in zip(distances[0], indices[0])
        ]
        return candidates, ranked

    query_embedding = embedding_model.encode([query], convert_to_numpy=True).astype('float32')
    faiss.normalize_L2(query_embedding)
    distances, indices = index.search(query_embedding, index.ntotal)
    ranked = [
        (chunked_data[int(idx)], float(score))
        for score, idx in zip(distances[0], indices[0])
    ]
    return chunked_data, ranked


def rank_chunks(query, chunked_data, index, k=5, section_filter=None):
    """Hybrid ranking: dense retrieval, BM25, then reciprocal rank fusion."""
    candidates, dense = _dense_ranked(query, chunked_data, index, section_filter)
    if not dense:
        return []
    return rank_candidates(query, candidates, dense, k=k)


def get_top_k_chunks(query, chunked_data, index, k=5, section_filter=None):
    """
    Retrieve top-k chunks with hybrid search and rank-based weighting.

    Dense sentence-transformer hits and BM25 hits are fused with reciprocal
    rank fusion. Same-paper sections near the fused cutoff are then promoted,
    and the kept chunks are reweighted by score-aware rank decay.
    """
    ranked = rank_chunks(query, chunked_data, index, k=k, section_filter=section_filter)[:k]
    if not ranked:
        return [], [], []
    retrieved_chunks = [chunk for chunk, _ in ranked]
    scores = np.asarray([score for _, score in ranked], dtype=float)
    weights = apply_rank_based_weighting(scores, k=len(retrieved_chunks))
    return retrieved_chunks, weights, scores

def get_available_sections(chunked_data):
    """Get list of unique sections in the document"""
    sections = list(set([item['section'] for item in chunked_data]))
    return sorted(sections)

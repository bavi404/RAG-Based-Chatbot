import openai
import os

from eval.checks import is_abstention
from src.abstention import ABSTENTION, refusal_reason
from src.citations import any_claim_supported, attach_evidence
from src.hierarchy import format_chunk_context

openai.api_key = os.getenv("OPENAI_API_KEY")

def generate_response(retrieved_chunks, weights, query, show_sources=True):
    """
    Generate response using rank-weighted chunks from scientific paper sections
    
    Args:
        retrieved_chunks: List of dicts with 'text', 'section', 'section_start'
        weights: Array of weights for each chunk (based on relevance rank)
        query: User's question
        show_sources: Whether to include source sections in response
    """
    
    if refusal_reason(query, retrieved_chunks):
        return ABSTENTION

    # Build weighted context with section information
    context_parts = []

    for i, (chunk, weight) in enumerate(zip(retrieved_chunks, weights)):
        # Higher weight = more important, so we emphasize it
        importance = "PRIMARY" if i == 0 else "SECONDARY" if i < 3 else "SUPPORTING"
        
        context_parts.append(
            f"[{importance} CONTEXT - Relevance: {weight:.2%}]\n"
            f"{format_chunk_context(chunk)}\n"
        )

    context = "\n".join(context_parts)

    prompt = f"""
You are an expert research assistant analyzing a scientific paper. Use ONLY the provided context to answer the question.

IMPORTANT INSTRUCTIONS:
- Pay MORE attention to PRIMARY context (highest relevance) than SECONDARY or SUPPORTING context
- Write each factual claim as its own plain sentence. Do not add a citation or a source list. Evidence is attached after you answer.
- The matched excerpt is the retrieved chunk. Use the surrounding context when the excerpt alone is incomplete.
- Synthesize information across sections when relevant
- Provide specific, factual answers based on the paper's content
- If the context does not state the answer, reply exactly: "{ABSTENTION}"
- Do not use outside knowledge. Do not state a number, name, or cause that the context never writes down.
- If two passages give different numbers for the same model, dataset, and split, state both numbers and do not choose one.
- If a number belongs to a different model, dataset, or split, say which setting it belongs to.
- Do not present a comparison as a stated result unless the context states that comparison.

CONTEXT FROM SCIENTIFIC PAPER:
{context}

QUESTION:
{query}

Provide the answer as plain sentences.
"""

    response = openai.chat.completions.create(
        model="gpt-4o-mini",  # Using GPT-4 for better scientific reasoning
        messages=[
            {"role": "system", "content": "You are an expert research assistant helping analyze scientific papers with high factual accuracy."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.2,  # Lower temperature for more factual responses
        max_tokens=800
    )

    answer = response.choices[0].message.content or ""
    if is_abstention(answer) or not any_claim_supported(answer, retrieved_chunks):
        return ABSTENTION
    if show_sources:
        answer = attach_evidence(answer, retrieved_chunks)
    return answer

"""Text chunking module for splitting documents into fixed-size token-based chunks.

Uses tiktoken for accurate token counting and preserves sentence boundaries where possible.
"""

import tiktoken
from typing import List
from rag_voice_chat.config import CHUNK_SIZE, CHUNK_OVERLAP


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
    encoding_name: str = "cl100k_base"  # GPT-4 tokenizer
) -> List[str]:
    """Split text into fixed-size token-based chunks with overlap.
    
    Args:
        text: Input text to chunk
        chunk_size: Target number of tokens per chunk (default: 512)
        overlap: Number of tokens to overlap between chunks (default: 102, ~20%)
        encoding_name: Tiktoken encoding to use (default: cl100k_base for GPT-4)
    
    Returns:
        List of text chunks
    """
    if not text or not text.strip():
        return []
    
    # Initialize tokenizer
    encoding = tiktoken.get_encoding(encoding_name)
    
    # Tokenize the entire text
    tokens = encoding.encode(text)
    
    if len(tokens) <= chunk_size:
        return [text]
    
    chunks = []
    start_idx = 0
    
    while start_idx < len(tokens):
        # Extract chunk
        end_idx = min(start_idx + chunk_size, len(tokens))
        chunk_tokens = tokens[start_idx:end_idx]
        
        # Decode tokens back to text
        chunk_text = encoding.decode(chunk_tokens)
        chunks.append(chunk_text)
        
        # Move start index forward, accounting for overlap
        if end_idx >= len(tokens):
            break
        start_idx = end_idx - overlap
    
    # Post-process: try to preserve sentence boundaries
    # This is a simple heuristic - split on sentence endings when possible
    refined_chunks = []
    for chunk in chunks:
        # If chunk is small enough, keep as is
        chunk_tokens = encoding.encode(chunk)
        if len(chunk_tokens) <= chunk_size:
            refined_chunks.append(chunk)
        else:
            # Try to split on sentence boundaries
            sentences = _split_on_sentences(chunk)
            current_sentence_group = []
            current_tokens = 0
            
            for sentence in sentences:
                sent_tokens = encoding.encode(sentence)
                if current_tokens + len(sent_tokens) <= chunk_size:
                    current_sentence_group.append(sentence)
                    current_tokens += len(sent_tokens)
                else:
                    if current_sentence_group:
                        refined_chunks.append(" ".join(current_sentence_group))
                    current_sentence_group = [sentence]
                    current_tokens = len(sent_tokens)
            
            if current_sentence_group:
                refined_chunks.append(" ".join(current_sentence_group))
    
    return refined_chunks if refined_chunks else chunks


def _split_on_sentences(text: str) -> List[str]:
    """Split text into sentences using simple heuristics.
    
    Args:
        text: Input text
    
    Returns:
        List of sentences
    """
    import re
    # Split on sentence endings (period, exclamation, question mark)
    # followed by space and capital letter or end of string
    sentences = re.split(r'([.!?])\s+(?=[A-Z])', text)
    
    # Recombine sentences with their punctuation
    result = []
    for i in range(0, len(sentences) - 1, 2):
        if i + 1 < len(sentences):
            result.append(sentences[i] + sentences[i + 1])
        else:
            result.append(sentences[i])
    
    if len(sentences) % 2 == 1:
        result.append(sentences[-1])
    
    # Filter out empty sentences
    return [s.strip() for s in result if s.strip()]

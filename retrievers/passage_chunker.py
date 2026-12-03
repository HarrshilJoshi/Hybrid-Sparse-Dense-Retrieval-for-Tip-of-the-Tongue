from typing import Any, Dict, List, Optional
import re

def chunk_text_by_words(
    text: str,
    word_size: int = 200,
    overlap: int = 50
) -> List[str]:
    """
    Splits input text into overlapping word windows.
    
    Args:
        text: Input string.
        word_size: Target number of words per passage.
        overlap: Number of overlapping words between consecutive passages.
        
    Returns:
        List of chunked text strings.
    """
    if not text or not text.strip():
        return []
    
    # Clean whitespace and split into words
    words = text.strip().split()
    if len(words) <= word_size:
        return [" ".join(words)]
    
    step = max(1, word_size - overlap)
    chunks = []
    
    for i in range(0, len(words), step):
        chunk_words = words[i:i + word_size]
        if not chunk_words:
            break
        chunks.append(" ".join(chunk_words))
        if i + word_size >= len(words):
            break
            
    return chunks

def create_article_passages(
    doc_id: str,
    title: str,
    text: str,
    word_size: int = 200,
    overlap: int = 50,
    prepend_title: bool = True,
    max_passages: Optional[int] = None
) -> List[Dict[str, Any]]:
    """
    Segments an article into passage objects with metadata.
    
    Args:
        doc_id: Document identifier.
        title: Article title.
        text: Full article text.
        word_size: Number of words per passage.
        overlap: Number of overlapping words.
        prepend_title: Whether to prepend title to each passage text.
        max_passages: Maximum passages to retain per article (None for all).
        
    Returns:
        List of dicts with keys: passage_id, doc_id, title, text, passage_idx.
    """
    chunks = chunk_text_by_words(text, word_size=word_size, overlap=overlap)
    clean_title = (title or "").strip()
    
    if not chunks:
        # Fallback for empty text: single passage containing title
        fallback_text = clean_title if clean_title else f"Document {doc_id}"
        return [{
            "passage_id": f"{doc_id}_p0",
            "doc_id": str(doc_id),
            "title": clean_title,
            "text": fallback_text,
            "passage_idx": 0
        }]
    
    if max_passages is not None and max_passages > 0:
        chunks = chunks[:max_passages]
        
    passages = []
    for idx, c in enumerate(chunks):
        if prepend_title and clean_title:
            passage_text = f"{clean_title}. {c}"
        else:
            passage_text = c
            
        passages.append({
            "passage_id": f"{doc_id}_p{idx}",
            "doc_id": str(doc_id),
            "title": clean_title,
            "text": passage_text,
            "passage_idx": idx
        })
        
    return passages


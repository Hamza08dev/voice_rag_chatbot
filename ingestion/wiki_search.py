"""Wikipedia article search and extraction module.

Uses the official Wikipedia API to search for and extract article content.
"""

import argparse
import wikipedia
from pathlib import Path
from typing import Optional
from rag_voice_chat.config import WIKIPEDIA_ARTICLE_PATH


def search_and_extract(query: str) -> str:
    """Search for a Wikipedia article and extract its plaintext content.
    
    Args:
        query: Search query string
    
    Returns:
        Extracted article text as plain string
    
    Raises:
        wikipedia.exceptions.DisambiguationError: If query matches multiple articles
        wikipedia.exceptions.PageError: If no article found
        Exception: For other Wikipedia API errors
    """
    try:
        # Search for the article
        search_results = wikipedia.search(query, results=1)
        
        if not search_results:
            raise wikipedia.exceptions.PageError(query)
        
        # Get the page title
        page_title = search_results[0]
        
        # Fetch the page
        page = wikipedia.page(page_title)
        
        # Extract clean plaintext (no HTML)
        content = page.content
        
        return content
    
    except wikipedia.exceptions.DisambiguationError as e:
        # If disambiguation page, use the first option
        page_title = e.options[0]
        page = wikipedia.page(page_title)
        return page.content
    
    except wikipedia.exceptions.PageError:
        raise ValueError(f"No Wikipedia article found for query: '{query}'")
    
    except Exception as e:
        raise Exception(f"Error fetching Wikipedia article: {str(e)}")


def save_article(text: str, output_path: Optional[Path] = None) -> None:
    """Save article text to file.
    
    Args:
        text: Article text to save
        output_path: Path to save file (default: WIKIPEDIA_ARTICLE_PATH from config)
    """
    if output_path is None:
        output_path = WIKIPEDIA_ARTICLE_PATH
    
    # Ensure parent directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Write text to file
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(text)
    
    print(f"Article saved to: {output_path}")


def main():
    """CLI entry point for Wikipedia ingestion."""
    parser = argparse.ArgumentParser(
        description="Search and extract Wikipedia articles for RAG system"
    )
    parser.add_argument(
        "query",
        type=str,
        help="Search query for Wikipedia article"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help=f"Output file path (default: {WIKIPEDIA_ARTICLE_PATH})"
    )
    
    args = parser.parse_args()
    
    try:
        print(f"Searching Wikipedia for: '{args.query}'...")
        article_text = search_and_extract(args.query)
        
        output_path = Path(args.output) if args.output else None
        save_article(article_text, output_path)
        
        print(f"Successfully extracted {len(article_text)} characters")
        print(f"Article preview (first 200 chars):\n{article_text[:200]}...")
    
    except ValueError as e:
        print(f"Error: {e}")
        return 1
    
    except Exception as e:
        print(f"Unexpected error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())

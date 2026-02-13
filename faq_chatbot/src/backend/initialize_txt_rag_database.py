#!/usr/bin/env python3
"""
Initialize the RAG database with txt files from the docs directory.
This script sets up the vector database by chunking and embedding the txt files.

Usage:
    python initialize_txt_rag_database.py [--force-rebuild] [--docs-path PATH]
"""

import argparse
import sys
import os
from pathlib import Path

# Add current directory to path for imports
sys.path.append(os.path.dirname(__file__))

from faq_chatbot.src.backend.rag_system import initialize_rag_system, get_system_status

def main():
    """Initialize the RAG database with txt files"""
    
    parser = argparse.ArgumentParser(description='Initialize SkillPulse RAG database with txt files')
    parser.add_argument('--force-rebuild', action='store_true',
                        help='Force rebuild the database even if it exists')
    parser.add_argument('--docs-path', default='../../docs/',
                        help='Path to directory containing txt files (default: ../../docs/)')
    
    args = parser.parse_args()
    
    print("SkillPulse RAG Database Initialization (TXT Files)")
    print("=" * 60)
    
    # Resolve the docs path
    docs_path = Path(args.docs_path).resolve()
    print(f"Docs directory: {docs_path}")
    
    if not docs_path.exists():
        print(f"Docs directory not found: {docs_path}")
        print("Please ensure the docs directory exists and contains .txt files")
        return 1
    
    # Check for txt files
    txt_files = list(docs_path.glob("*.txt"))
    if not txt_files:
        print(f"No .txt files found in: {docs_path}")
        return 1
    
    print(f"Found {len(txt_files)} txt files:")
    for txt_file in txt_files:
        print(f"  - {txt_file.name}")
    
    print(f"\n{'Rebuilding' if args.force_rebuild else 'Building'} vector database...")
    
    # Initialize the RAG system
    success = initialize_rag_system(
        data_source=str(docs_path),
        force_rebuild=args.force_rebuild
    )
    
    if not success:
        print("\nDatabase initialization failed!")
        print("Check the logs above for error details")
        return 1
    
    # Verify the system
    print("\nVerifying system status...")
    status = get_system_status()
    
    print(f"\nSystem Status:")
    print(f"  Ready: {status.get('ready', False)}")
    print(f"  Documents: {status.get('document_count', 0)}")
    print(f"  Embedding Model: {status.get('embedding_model', False)}")
    print(f"  Chat Model: {status.get('chat_model', False)}")
    print(f"  Vector Store: {status.get('vectorstore', False)}")
    print(f"  RAG Chain: {status.get('rag_chain', False)}")
    
    if status.get('ready', False):
        print(f"\n Database initialization completed successfully!")
        print(f" The system is ready to answer questions about SkillPulse!")
        print(f"\n You can now start the enhanced chat server with:")
        print(f"   cd faq_chatbot && python src/backend/app.py")
    else:
        print(f"\n  System initialized but not fully ready")
        print(f" Check the status details above")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())
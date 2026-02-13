#!/usr/bin/env python3
"""
Initialize the RAG database with txt files from the data_narration/docs directory.

Usage:
    python3 initialize_txt_rag_database.py [--force-rebuild] [--docs-path PATH]
"""

import argparse
import sys
import os
from pathlib import Path

# Ensure local imports work
sys.path.append(os.path.dirname(__file__))

from rag_system import initialize_rag_system, get_system_status


def main():
    parser = argparse.ArgumentParser(description='Initialize Data Narration RAG database with txt files')
    parser.add_argument('--force-rebuild', action='store_true', help='Force rebuild the database even if it exists')
    parser.add_argument('--docs-path', default='../../docs/', help='Path to directory containing txt files (default: ../../docs/)')
    parser.add_argument('--analytics-path', default='../../analytics/', help='Optional: path to analytics images (OCR or vision)')
    parser.add_argument('--use-vision-analytics', action='store_true', help='If set, use a vision-capable model to summarize analytics images for ingestion')
    parser.add_argument('--vision-limit', type=int, default=0, help='Optional cap on number of analytics images to summarize with vision (0 = all)')
    parser.add_argument('--coaching-only', action='store_true', help='If set, load only the coaching.txt content into the vector DB (no analytics)')
    args = parser.parse_args()

    print("Data Narration RAG Database Initialization (TXT Files)")
    print("=" * 60)

    docs_path = Path(args.docs_path).resolve()
    print(f"Docs directory: {docs_path}")
    analytics_path = Path(args.analytics_path).resolve()
    if analytics_path.exists():
        print(f"Analytics directory: {analytics_path}")
    else:
        print(f"Analytics directory not found (optional): {analytics_path}")
    if not docs_path.exists():
        print(f"Docs directory not found: {docs_path}")
        print("Please ensure the docs directory exists and contains .txt files")
        return 1

    txt_files = list(docs_path.glob("*.txt"))
    if not txt_files:
        print(f"No .txt files found in: {docs_path}")
        return 1

    print(f"Found {len(txt_files)} txt files:")
    for txt_file in txt_files:
        print(f"  - {txt_file.name}")

    print(f"\n{'Rebuilding' if args.force_rebuild else 'Building'} vector database...")
    success = initialize_rag_system(
        data_source=str(docs_path),
        force_rebuild=args.force_rebuild,
        analytics_dir=(str(analytics_path) if analytics_path.exists() else None),
        use_vision_analytics=args.use_vision_analytics,
        vision_limit=(args.vision_limit if args.vision_limit > 0 else None),
        coaching_only=args.coaching_only,
    )
    if not success:
        print("\nDatabase initialization failed!")
        print("Check the logs above for error details")
        return 1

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
        print(f" The system is ready to generate 'Focus of the Day'.")
        print(f"\n You can now start the server with:")
        print(f"   cd data_narration && python src/backend/app.py")
    else:
        print(f"\n  System initialized but not fully ready. Check the status details above")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())



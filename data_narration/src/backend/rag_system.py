import json
import os
from typing import List, Dict, Any, Optional
from pathlib import Path
import logging
import base64
import mimetypes

# LangChain imports
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain.chains import RetrievalQA
from langchain_core.messages import HumanMessage

# OpenAI token counting
import tiktoken

# Environment variables
from dotenv import load_dotenv

# Optional OCR dependencies
try:
    from PIL import Image  # type: ignore
    import pytesseract  # type: ignore
    OCR_AVAILABLE = True
except Exception:  # pragma: no cover
    OCR_AVAILABLE = False

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SmartChunker:
    """Smart chunking strategy for documentation and coaching content"""
    
    def __init__(self, max_tokens: int = 800, overlap_tokens: int = 100):
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=max_tokens * 4,
            chunk_overlap=overlap_tokens * 4,
            separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""],
            length_function=self._count_tokens
        )
    
    def _count_tokens(self, text: str) -> int:
        try:
            encoding = tiktoken.encoding_for_model("gpt-4")
            return len(encoding.encode(text))
        except Exception:
            return len(text.split()) * 1.3
    
    def chunk_document(self, record: Dict[str, Any]) -> List[Document]:
        documents = []
        metadata = {
            'type': record.get('type', ''),
            'source': record.get('source', ''),
            'question': record['question']
        }
        if 'category' in record:
            metadata['category'] = record['category']
        if 'section_title' in record:
            metadata['section_title'] = record['section_title']
        full_text = f"Question: {record['question']}\nAnswer: {record['answer']}"
        token_count = self._count_tokens(full_text)
        if token_count <= self.max_tokens:
            documents.append(Document(page_content=full_text, metadata=metadata))
        else:
            answer_text = record['answer']
            if token_count > self.max_tokens * 2:
                chunks = self._smart_chunk_long_document(answer_text, record['question'])
            else:
                chunks = self.text_splitter.split_text(answer_text)
            for i, chunk in enumerate(chunks):
                chunk_text = f"Question: {record['question']}\nAnswer (Part {i+1}): {chunk}"
                chunk_metadata = metadata.copy()
                chunk_metadata['chunk_index'] = i
                chunk_metadata['total_chunks'] = len(chunks)
                documents.append(Document(page_content=chunk_text, metadata=chunk_metadata))
        return documents
    
    def _smart_chunk_long_document(self, text: str, question: str) -> List[str]:
        chunks = []
        current_chunk = ""
        sentences = self._split_into_sentences(text)
        for sentence in sentences:
            test_chunk = current_chunk + ("\n" if current_chunk else "") + sentence
            test_full_text = f"Question: {question}\nAnswer: {test_chunk}"
            if self._count_tokens(test_full_text) <= self.max_tokens:
                current_chunk = test_chunk
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence
        if current_chunk:
            chunks.append(current_chunk.strip())
        return chunks
    
    def _split_into_sentences(self, text: str) -> List[str]:
        import re
        sentence_pattern = r'(?<=[.!?])\s+(?=[A-Z]|\d+\.)'
        paragraphs = text.split('\n\n')
        sentences = []
        for paragraph in paragraphs:
            if paragraph.strip():
                para_sentences = re.split(sentence_pattern, paragraph.strip())
                for i, sentence in enumerate(para_sentences):
                    if sentence.strip():
                        if i == 0 and len(sentences) > 0:
                            sentences.append("\n" + sentence.strip())
                        else:
                            sentences.append(sentence.strip())
        return sentences
    
    def process_all_records(self, records: List[Dict[str, Any]]) -> List[Document]:
        all_documents = []
        for record in records:
            documents = self.chunk_document(record)
            all_documents.extend(documents)
        return all_documents


class SkillPulseRAGSystem:
    """Complete RAG system for Data Narration coaching docs"""
    
    def __init__(self,
                 openai_api_key: Optional[str] = None,
                 persist_directory: str = str(Path(__file__).resolve().parents[3] / "chroma_db"),
                 collection_name: str = "data_narration_coaching",
                 embedding_model: str = "text-embedding-3-small",
                 chat_model: str = "gpt-4o",
                 load_only: bool = False):
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.embedding_model_name = embedding_model
        self.chat_model_name = chat_model
        self.load_only = load_only
        self._load_environment()
        if openai_api_key:
            os.environ["OPENAI_API_KEY"] = openai_api_key
        self.api_key = os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API key not found. Please set OPENAI_API_KEY in your environment.")
        self.chunker = SmartChunker(max_tokens=800, overlap_tokens=100) if not load_only else None
        self.embedding_model = None
        self.chat_model = None
        self.vectorstore = None
        self.rag_chain = None
        self._initialize_models()

    # ===== Optional analytics OCR ingestion =====
    def _ocr_image(self, image_path: Path) -> str:
        if not OCR_AVAILABLE:
            return ""
        try:
            with Image.open(image_path) as img:
                text = pytesseract.image_to_string(img)
                return (text or "").strip()
        except Exception:
            return ""

    def _image_file_to_data_url(self, path: Path) -> str:
        """Convert an image file to a data: URL for safe, local vision input."""
        mime, _ = mimetypes.guess_type(str(path))
        if not mime:
            mime = "image/png"
        with open(path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        return f"data:{mime};base64,{b64}"

    def _vision_summarize_image(self, image_path: Path, instruction: Optional[str] = None) -> str:
        """Use a vision-capable chat model to summarize an image in 2–4 sentences."""
        data_url = self._image_file_to_data_url(image_path)
        prompt_text = instruction or (
            "Provide a concise 2–4 sentence summary describing the key information in this image. "
            "If it is a chart, mention the main trend and any notable numbers visible."
        )
        try:
            content = [
                {"type": "text", "text": prompt_text},
                {"type": "image_url", "image_url": {"url": data_url}},
            ]
            message = HumanMessage(content=content)
            result = self.chat_model.invoke([message])
            return result.content if hasattr(result, "content") else str(result)
        except Exception as e:
            logger.warning(f"Vision summarize failed for {image_path.name}: {e}")
            return ""

    def _vision_extract_json(self, image_path: Path, instruction: str) -> Optional[Dict[str, Any]]:
        """Call a vision-capable model with a strict JSON instruction and attempt to parse the result."""
        data_url = self._image_file_to_data_url(image_path)
        try:
            content = [
                {"type": "text", "text": instruction},
                {"type": "image_url", "image_url": {"url": data_url}},
            ]
            message = HumanMessage(content=content)
            result = self.chat_model.invoke([message])
            text = result.content if hasattr(result, "content") else str(result)
            text = (text or "").strip()
            # Strip code fences if present
            if text.startswith("```") and text.endswith("```"):
                inner = text.strip('`')
                parts = inner.split("\n", 1)
                if len(parts) == 2 and parts[0].lower() in ("json", "javascript"):
                    text = parts[1].strip()
                else:
                    text = parts[-1].strip()
            try:
                return json.loads(text)
            except Exception:
                return None
        except Exception as e:
            logger.warning(f"Vision JSON extract failed for {image_path.name}: {e}")
            return None

    def extract_skills_ranking(self, analytics_dir: str) -> Dict[str, Any]:
        """Extract all skills and their relative ranking from the skills analytics image.

        Returns a dict with keys: skills (list of {name, score|null, rank}), strongest_to_weakest (list of names).
        """
        result: Dict[str, Any] = {"skills": [], "strongest_to_weakest": []}
        try:
            directory = Path(analytics_dir)
            if not directory.exists():
                return result
            images = [p for p in sorted(directory.iterdir()) if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif"}]
            skills_img: Optional[Path] = next((p for p in images if "skills" in p.stem.lower()), None)
            if not skills_img:
                return result
            instruction = (
                "Extract ALL communication skill labels visible in the image and their relative ranking from strongest to weakest. "
                "Only the top two and bottom two may show numeric scores; include those numbers when visible and set score to null when not visible. "
                "Respond with STRICT JSON: {\"skills\": [{\"name\": \"Skill\", \"score\": number|null, \"rank\": 1}], \"strongest_to_weakest\": [\"Skill\", ...]} "
                "The skills list must include every visible skill exactly once with a 1-based rank where 1 is strongest. No commentary."
            )
            data = self._vision_extract_json(skills_img, instruction) or {}
            skills = data.get("skills") or []
            order = data.get("strongest_to_weakest") or []
            # Basic normalization of names
            def _norm_name(s: str) -> str:
                return " ".join((s or "").split()).strip()
            for s in skills:
                if isinstance(s, dict):
                    s["name"] = _norm_name(str(s.get("name", "")))
            result["skills"] = skills
            result["strongest_to_weakest"] = [ _norm_name(str(n)) for n in order if isinstance(n, str) ]
            return result
        except Exception as e:
            logger.warning(f"extract_skills_ranking failed: {e}")
            return result

    def extract_practice_stats(self, analytics_dir: str) -> Dict[str, Any]:
        """Extract recent practice stats from the activity analytics image.

        Returns keys: practice_sessions, practice_minutes, meetings, window_days (when visible).
        """
        result: Dict[str, Any] = {}
        try:
            directory = Path(analytics_dir)
            if not directory.exists():
                return result
            images = [p for p in sorted(directory.iterdir()) if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif"}]
            activity_img: Optional[Path] = next((p for p in images if "activity" in p.stem.lower()), None)
            if not activity_img:
                return result
            instruction = (
                "Extract recent practice stats from the image. Respond with STRICT JSON: "
                "{\"practice_sessions\": number|null, \"practice_minutes\": number|null, \"meetings\": number|null, \"window_days\": number|null}. "
                "No commentary."
            )
            data = self._vision_extract_json(activity_img, instruction) or {}
            # Coerce types
            for k in ("practice_sessions", "practice_minutes", "meetings", "window_days"):
                v = data.get(k)
                if isinstance(v, str) and v.isdigit():
                    data[k] = int(v)
            return data
        except Exception as e:
            logger.warning(f"extract_practice_stats failed: {e}")
            return result

    def retrieve_coaching_snippets_for_skills(self, skills: List[str], per_skill_k: int = 2) -> Dict[str, List[str]]:
        """Retrieve short coaching snippets for each requested skill from the 'coaching' doc only.

        This intentionally restricts retrieval to documentation with source 'coaching'.
        """
        snippets: Dict[str, List[str]] = {}
        if not self.vectorstore:
            return snippets
        try:
            retriever = self.vectorstore.as_retriever(
                search_type="similarity",
                search_kwargs={
                    "k": per_skill_k,
                    "filter": {"type": "documentation", "source": "coaching"},
                },
            )
            for skill in skills:
                docs = retriever.get_relevant_documents(skill)
                parts: List[str] = []
                for d in docs:
                    text = d.page_content
                    if len(text) > 600:
                        text = text[:600] + "..."
                    parts.append(text)
                snippets[skill] = parts
        except Exception as e:
            logger.warning(f"Coaching snippet retrieval failed: {e}")
        return snippets

    def load_analytics_ocr(self, analytics_dir: str) -> List[Dict[str, Any]]:
        """Read analytics images and extract text to index into the vector DB.

        Returns a list of records compatible with the regular ingestion format.
        Safe no-op if OCR libraries are not installed.
        """
        records: List[Dict[str, Any]] = []
        try:
            directory = Path(analytics_dir)
            if not directory.exists():
                return records
            for path in sorted(directory.iterdir()):
                if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".gif"}:
                    continue
                ocr_text = self._ocr_image(path)
                if not ocr_text:
                    # Fallback to filename as minimal signal
                    ocr_text = f"Analytics image: {path.stem.replace('_', ' ').title()}"
                records.append({
                    'question': path.stem.replace('_', ' ').title(),
                    'answer': ocr_text,
                    'type': 'analytics_image',
                    'source': 'analytics',
                    'category': 'Analytics',
                    'section_title': path.stem
                })
        except Exception:
            return records
        return records

    def load_analytics_vision(self, analytics_dir: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """Summarize analytics images with a vision model and return ingestion-ready records."""
        records: List[Dict[str, Any]] = []
        try:
            directory = Path(analytics_dir)
            if not directory.exists():
                return records
            images = [p for p in sorted(directory.iterdir()) if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif"}]
            if limit is not None and limit > 0:
                images = images[:limit]
            for path in images:
                summary = self._vision_summarize_image(path)
                if not summary:
                    # Fallback to filename as minimal signal
                    summary = f"Analytics image (vision): {path.stem.replace('_', ' ').title()}"
                records.append({
                    'question': path.stem.replace('_', ' ').title(),
                    'answer': summary.strip(),
                    'type': 'analytics_image_vision',
                    'source': 'analytics_vision',
                    'category': 'Analytics',
                    'section_title': path.stem
                })
        except Exception as e:
            logger.warning(f"Vision analytics load failed: {e}")
            return records
        return records
    
    def _load_environment(self):
        env_paths = [
            Path.cwd() / ".env",
            Path(__file__).parent / ".env",
            Path(__file__).parent.parent / ".env",
            Path(__file__).parent.parent.parent / ".env",
            Path(__file__).parent.parent.parent.parent / ".env",
        ]
        for env_path in env_paths:
            if env_path.exists():
                load_dotenv(env_path)
                logger.info(f"Loaded environment from: {env_path}")
                break
        else:
            # Final fallback: try default find in current process
            load_dotenv()
    
    def _initialize_models(self):
        try:
            self.embedding_model = OpenAIEmbeddings(
                model=self.embedding_model_name,
                openai_api_key=self.api_key,
                dimensions=1536
            )
            self.chat_model = ChatOpenAI(
                model=self.chat_model_name,
                openai_api_key=self.api_key,
                temperature=0.1
            )
            logger.info("OpenAI models initialized successfully for Data Narration")
        except Exception as e:
            logger.error(f"Error initializing OpenAI models: {e}")
            raise
    
    def _initialize_vectorstore(self):
        try:
            os.makedirs(self.persist_directory, exist_ok=True)
            self.vectorstore = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embedding_model,
                persist_directory=self.persist_directory
            )
            logger.info("ChromaDB initialized successfully for Data Narration")
            return True
        except Exception as e:
            logger.error(f"Error initializing ChromaDB: {e}")
            return False
    
    def load_data(self, data_source: str) -> List[Dict[str, Any]]:
        try:
            if data_source.endswith('.json'):
                with open(data_source, 'r', encoding='utf-8') as file:
                    data = json.load(file)
                logger.info(f"Loaded {len(data)} records from {data_source}")
                return data
            else:
                return self._load_text_files(data_source)
        except FileNotFoundError:
            logger.error(f"Data file not found: {data_source}")
            return []
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            return []
    
    def _load_text_files(self, directory_path: str) -> List[Dict[str, Any]]:
        documents = []
        try:
            directory = Path(directory_path)
            if not directory.exists():
                logger.error(f"Directory not found: {directory_path}")
                return []
            txt_files = list(directory.glob("*.txt"))
            if not txt_files:
                logger.warning(f"No .txt files found in: {directory_path}")
                return []
            logger.info(f"Found {len(txt_files)} text files to process")
            for txt_file in txt_files:
                file_documents = self._process_text_file(txt_file)
                documents.extend(file_documents)
                logger.info(f"Processed {txt_file.name}: {len(file_documents)} sections")
            logger.info(f"Total loaded: {len(documents)} document sections from {len(txt_files)} files")
            return documents
        except Exception as e:
            logger.error(f"Error loading text files: {e}")
            return []
    
    def _process_text_file(self, file_path: Path) -> List[Dict[str, Any]]:
        documents = []
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                content = file.read()
            file_name = file_path.stem
            # Data Narration does not use FAQ-formatted txt; process as general documentation
            documents = self._process_general_file(content, file_name)
            return documents
        except Exception as e:
            logger.error(f"Error processing file {file_path}: {e}")
            return []
    
    def _process_general_file(self, content: str, source_file: str) -> List[Dict[str, Any]]:
        """Create records from general text by splitting into sections.

        For Data Narration we do not synthesize extra questions. We use the
        section title as the retrieval cue and keep the section content as the
        answer text for embedding.
        """
        documents: List[Dict[str, Any]] = []
        sections = self._split_into_sections(content)
        for _, (title, section_content) in enumerate(sections):
            if not section_content.strip():
                continue
            section_title = title or source_file.replace('_', ' ').title()
            documents.append({
                'question': section_title,  # used only as a short label
                'answer': section_content.strip(),
                'type': 'documentation',
                'source': source_file,
                'category': source_file.replace('_', ' ').title(),
                'section_title': section_title
            })
        return documents
    
    def _split_into_sections(self, content: str) -> List[tuple]:
        sections = []
        lines = content.split('\n')
        current_title = None
        current_content = []
        i = 0
        while i < len(lines):
            line = lines[i].strip()
            if i + 1 < len(lines):
                next_line = lines[i + 1].strip()
                if next_line and all(c in '=-' for c in next_line) and len(next_line) >= 3:
                    if current_title is not None:
                        sections.append((current_title, '\n'.join(current_content).strip()))
                    current_title = line
                    current_content = []
                    i += 2
                    continue
            if current_title is not None:
                current_content.append(lines[i])
            elif line:
                if not current_title:
                    current_title = "Introduction"
                    current_content = [lines[i]]
            i += 1
        if current_title is not None:
            sections.append((current_title, '\n'.join(current_content).strip()))
        return sections
    
    # Removed _generate_natural_question: not needed for Data Narration
    
    def setup_vectorstore(self, data: List[Dict[str, Any]], force_rebuild: bool = False):
        if not self._initialize_vectorstore():
            raise Exception("Failed to initialize vector store")
        try:
            current_count = self.vectorstore._collection.count()
            expected_count = len(data)
            logger.info(f"Current documents in collection: {current_count}")
            logger.info(f"Expected documents: {expected_count}")
            if current_count >= expected_count and not force_rebuild:
                logger.info("Collection already has sufficient documents. Using existing data.")
                return True
            if force_rebuild and current_count > 0:
                logger.info("Force rebuild requested. Clearing existing collection...")
                self.vectorstore.delete_collection()
                self._initialize_vectorstore()
            logger.info("Processing documents with chunker...")
            documents = self.chunker.process_all_records(data)
            logger.info(f"Generated {len(documents)} document chunks from {len(data)} records")
            batch_size = 50
            total_batches = (len(documents) + batch_size - 1) // batch_size
            for i in range(0, len(documents), batch_size):
                batch = documents[i:i + batch_size]
                batch_num = (i // batch_size) + 1
                logger.info(f"Processing batch {batch_num}/{total_batches} ({len(batch)} documents)...")
                self.vectorstore.add_documents(batch)
            final_count = self.vectorstore._collection.count()
            logger.info(f"Vector store setup complete! Total documents: {final_count}")
            return True
        except Exception as e:
            logger.error(f"Error setting up vector store: {e}")
            return False
    
    def initialize_rag_chain(self, k: int = 5):
        if not self.vectorstore:
            raise Exception("Vector store not initialized. Call setup_vectorstore() first.")
        try:
            # Use similarity search with a score threshold for higher-quality retrievals
            self.retriever = self.vectorstore.as_retriever(
                search_type="similarity_score_threshold",
                search_kwargs={"k": k, "score_threshold": 0.2}
            )
            self.rag_chain = RetrievalQA.from_chain_type(
                llm=self.chat_model,
                chain_type="stuff",
                retriever=self.retriever,
                return_source_documents=True,
                chain_type_kwargs={"prompt": None}
            )
            logger.info("RAG chain initialized successfully")
            return True
        except Exception as e:
            logger.error(f"Error initializing RAG chain: {e}")
            return False
    
    def query(self, question: str) -> Dict[str, Any]:
        if not self.rag_chain:
            return {
                "error": "RAG system not initialized. Please contact administrator.",
                "answer": "",
                "sources": []
            }
        try:
            # Optional: log retrieved doc count for observability
            try:
                if hasattr(self, 'retriever') and self.retriever:
                    docs = self.retriever.get_relevant_documents(question)
                    logger.info(f"Retriever returned {len(docs)} docs for query")
            except Exception:
                pass
            result = self.rag_chain.invoke({"query": question})
            answer = result["result"]
            source_docs = result["source_documents"]
            sources = []
            for doc in source_docs:
                source = {
                    "type": doc.metadata.get("type", "unknown"),
                    "question": doc.metadata.get("question", ""),
                    "category": doc.metadata.get("category"),
                    "content_preview": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content
                }
                sources.append(source)
            return {
                "answer": answer,
                "sources": sources,
                "source_count": len(sources)
            }
        except Exception as e:
            logger.error(f"Error in RAG query: {e}")
            return {
                "error": f"Error processing your question: {str(e)}",
                "answer": "I'm sorry, I encountered an error while trying to answer your question.",
                "sources": []
            }

    def query_analytics(self, question: str, k: int = 5) -> Dict[str, Any]:
        """Answer a question using ONLY analytics-derived documents.

        Applies a metadata filter so retrieval is grounded in analytics images
        (OCR or vision summaries) and not general documentation.
        """
        if not self.vectorstore or not self.chat_model:
            return {
                "error": "RAG system not initialized. Please contact administrator.",
                "answer": "",
                "sources": []
            }
        try:
            retriever = self.vectorstore.as_retriever(
                search_type="similarity_score_threshold",
                search_kwargs={
                    "k": k,
                    "score_threshold": 0.2,
                    # Restrict to analytics items only
                    "filter": {"type": {"$in": ["analytics_image", "analytics_image_vision"]}},
                },
            )
            chain = RetrievalQA.from_chain_type(
                llm=self.chat_model,
                chain_type="stuff",
                retriever=retriever,
                return_source_documents=True,
                chain_type_kwargs={"prompt": None},
            )

            # Optional: log retrieved doc count for observability
            try:
                docs = retriever.get_relevant_documents(question)
                logger.info(f"[Analytics] Retriever returned {len(docs)} docs for query")
            except Exception:
                pass

            result = chain.invoke({"query": question})
            answer = result["result"]
            source_docs = result["source_documents"]
            sources = []
            for doc in source_docs:
                source = {
                    "type": doc.metadata.get("type", "unknown"),
                    "question": doc.metadata.get("question", ""),
                    "category": doc.metadata.get("category"),
                    "content_preview": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                }
                sources.append(source)
            return {
                "answer": answer,
                "sources": sources,
                "source_count": len(sources),
            }
        except Exception as e:
            logger.error(f"Error in analytics-only RAG query: {e}")
            return {
                "error": f"Error processing your question: {str(e)}",
                "answer": "I'm sorry, I encountered an error while trying to answer your question.",
                "sources": [],
            }

    def query_coaching_only(self, question: str, k: int = 5) -> Dict[str, Any]:
        """Answer a question using ONLY the coaching documentation content."""
        if not self.vectorstore or not self.chat_model:
            return {
                "error": "RAG system not initialized. Please contact administrator.",
                "answer": "",
                "sources": []
            }
        try:
            retriever = self.vectorstore.as_retriever(
                search_type="similarity_score_threshold",
                search_kwargs={
                    "k": k,
                    "score_threshold": 0.2,
                    "filter": {"type": "documentation", "source": "coaching"},
                },
            )
            chain = RetrievalQA.from_chain_type(
                llm=self.chat_model,
                chain_type="stuff",
                retriever=retriever,
                return_source_documents=True,
                chain_type_kwargs={"prompt": None},
            )

            try:
                docs = retriever.get_relevant_documents(question)
                logger.info(f"[Coaching] Retriever returned {len(docs)} docs for query")
            except Exception:
                pass

            result = chain.invoke({"query": question})
            answer = result["result"]
            source_docs = result["source_documents"]
            sources = []
            for doc in source_docs:
                source = {
                    "type": doc.metadata.get("type", "unknown"),
                    "question": doc.metadata.get("question", ""),
                    "category": doc.metadata.get("category"),
                    "content_preview": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                }
                sources.append(source)
            return {
                "answer": answer,
                "sources": sources,
                "source_count": len(sources),
            }
        except Exception as e:
            logger.error(f"Error in coaching-only RAG query: {e}")
            return {
                "error": f"Error processing your question: {str(e)}",
                "answer": "I'm sorry, I encountered an error while trying to answer your question.",
                "sources": [],
            }

    def infer_lowest_skills_from_analytics(self, analytics_dir: str, top_n: int = 4) -> List[str]:
        """Infer lowest performing skills by summarizing the skills analytics image and parsing scores.

        Looks for a file with 'skills' in its name. Extracts pairs like 'Skill Name (32)'.
        Returns up to top_n lowest skills by score.
        """
        try:
            directory = Path(analytics_dir)
            if not directory.exists():
                return []
            candidates = [p for p in sorted(directory.iterdir()) if p.suffix.lower() in {'.png', '.jpg', '.jpeg', '.gif'} and 'skills' in p.stem.lower()]
            if not candidates:
                return []
            path = candidates[0]
            text = self._vision_summarize_image(path)
            if not text:
                return []
            import re
            pairs = []
            for m in re.finditer(r"([A-Za-z][A-Za-z ]{1,50})\s*\((\d{1,3})\)", text):
                name = m.group(1).strip()
                try:
                    score = int(m.group(2))
                except Exception:
                    continue
                # Normalize spacing
                name = re.sub(r"\s+", " ", name)
                pairs.append((name, score))
            if not pairs:
                return []
            pairs.sort(key=lambda x: x[1])
            return [n for n, _ in pairs[:max(1, top_n)]]
        except Exception as e:
            logger.warning(f"Infer lowest skills failed: {e}")
            return []
    
    def health_check(self) -> Dict[str, Any]:
        status = {
            "embedding_model": self.embedding_model is not None,
            "chat_model": self.chat_model is not None,
            "vectorstore": self.vectorstore is not None,
            "rag_chain": self.rag_chain is not None,
            "document_count": 0
        }
        if self.vectorstore:
            try:
                status["document_count"] = self.vectorstore._collection.count()
            except:
                status["document_count"] = -1
        status["ready"] = all([
            status["embedding_model"],
            status["chat_model"], 
            status["vectorstore"],
            status["rag_chain"],
            status["document_count"] > 0
        ])
        return status
    
    def is_database_initialized(self) -> bool:
        try:
            if not os.path.exists(self.persist_directory):
                return False
            temp_vectorstore = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embedding_model,
                persist_directory=self.persist_directory
            )
            count = temp_vectorstore._collection.count()
            return count > 0
        except Exception as e:
            logger.warning(f"Could not check database status: {e}")
            return False
    
    def load_existing_database(self) -> bool:
        try:
            if not self.is_database_initialized():
                logger.error("No existing database found. Please run initialization first.")
                return False
            if not self._initialize_vectorstore():
                return False
            if not self.initialize_rag_chain():
                return False
            document_count = self.vectorstore._collection.count()
            logger.info(f"Loaded existing database with {document_count} documents")
            return True
        except Exception as e:
            logger.error(f"Error loading existing database: {e}")
            return False
    
    def initialize_database(self, data: List[Dict[str, Any]], force_rebuild: bool = False) -> bool:
        try:
            if not self.setup_vectorstore(data, force_rebuild=force_rebuild):
                logger.error("Vector store setup failed.")
                return False
            if not self.initialize_rag_chain():
                logger.error("RAG chain initialization failed.")
                return False
            logger.info("Database initialization complete!")
            return True
        except Exception as e:
            logger.error(f"Database initialization failed: {e}")
            return False


# Global RAG system instance
rag_system = None


def initialize_rag_system(
    data_source: str = "../docs/",
    force_rebuild: bool = False,
    analytics_dir: Optional[str] = None,
    use_vision_analytics: bool = False,
    vision_limit: Optional[int] = None,
    coaching_only: bool = False,
) -> bool:
    global rag_system
    try:
        logger.info("Initializing Data Narration RAG System (with data processing)...")
        rag_system = SkillPulseRAGSystem(load_only=False)
        data = rag_system.load_data(data_source)
        # Restrict to coaching-only content if requested
        if coaching_only:
            before = len(data)
            data = [d for d in data if d.get('source') == 'coaching']
            logger.info(f"Coaching-only mode: {len(data)}/{before} records retained from 'coaching' doc")
        else:
            # Optionally merge analytics OCR/vision records
            if analytics_dir:
                if use_vision_analytics:
                    logger.info("Using vision model to summarize analytics images for ingestion")
                    data.extend(rag_system.load_analytics_vision(analytics_dir, limit=vision_limit))
                else:
                    data.extend(rag_system.load_analytics_ocr(analytics_dir))
        if not data:
            logger.error("No data loaded. RAG system initialization failed.")
            return False
        if not rag_system.initialize_database(data, force_rebuild=force_rebuild):
            logger.error("Database initialization failed.")
            return False
        logger.info("RAG System initialization complete!")
        return True
    except Exception as e:
        logger.error(f"Failed to initialize RAG system: {e}")
        rag_system = None
        return False


def load_rag_system() -> bool:
    global rag_system
    try:
        logger.info("Loading existing Data Narration RAG System...")
        rag_system = SkillPulseRAGSystem(load_only=True)
        if not rag_system.is_database_initialized():
            logger.error("No existing database found. Please run initialization first.")
            logger.info("Run: python initialize_txt_rag_database.py")
            return False
        if not rag_system.load_existing_database():
            logger.error("Failed to load existing database.")
            return False
        logger.info("RAG System loaded successfully!")
        return True
    except Exception as e:
        logger.error(f"Failed to load RAG system: {e}")
        rag_system = None
        return False


def get_answer(question: str) -> Dict[str, Any]:
    global rag_system
    if not rag_system:
        return {
            "error": "RAG system not initialized",
            "answer": "I'm sorry, the coaching knowledge system is not available right now.",
            "sources": []
        }
    return rag_system.query(question)


def get_analytics_answer(question: str) -> Dict[str, Any]:
    global rag_system
    if not rag_system:
        return {
            "error": "RAG system not initialized",
            "answer": "I'm sorry, the coaching knowledge system is not available right now.",
            "sources": [],
        }
    return rag_system.query_analytics(question)


def get_coaching_answer(question: str) -> Dict[str, Any]:
    global rag_system
    if not rag_system:
        return {
            "error": "RAG system not initialized",
            "answer": "I'm sorry, the coaching knowledge system is not available right now.",
            "sources": [],
        }
    return rag_system.query_coaching_only(question)


def get_lowest_skills_from_analytics(analytics_dir: str, top_n: int = 4) -> List[str]:
    global rag_system
    if not rag_system:
        return []
    return rag_system.infer_lowest_skills_from_analytics(analytics_dir, top_n)


def get_coaching_snippets_for_skills(skills: List[str], per_skill_k: int = 2) -> Dict[str, List[str]]:
    global rag_system
    if not rag_system:
        return {}
    return rag_system.retrieve_coaching_snippets_for_skills(skills, per_skill_k)


def get_system_status() -> Dict[str, Any]:
    global rag_system
    if not rag_system:
        return {
            "ready": False,
            "error": "RAG system not initialized"
        }
    return rag_system.health_check()



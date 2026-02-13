"""
Combined RAG system module for SkillPulse

Contains:
- SmartChunker
- SkillPulseRAGSystem (base)
- EnhancedRAGSystem (custom prompt + optional 20-turn memory)

This consolidates logic previously split across `rag_system.py` and
`enhanced_rag_system.py` for a simpler import surface.
"""

from __future__ import annotations

import json
import os
from typing import List, Dict, Any, Optional
from pathlib import Path
import logging

# LangChain imports used by base system
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain.chains import RetrievalQA

# OpenAI and tiktoken for token counting
import tiktoken

# Environment variables
from dotenv import load_dotenv

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SmartChunker:
    """Smart chunking strategy for FAQ and Help documents"""

    def __init__(self, max_tokens: int = 800, overlap_tokens: int = 100):
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=max_tokens * 4,
            chunk_overlap=overlap_tokens * 4,
            separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""],
            length_function=self._count_tokens,
        )

    def _count_tokens(self, text: str) -> int:
        try:
            encoding = tiktoken.encoding_for_model("gpt-4")
            return len(encoding.encode(text))
        except Exception:
            return int(len(text.split()) * 1.3)

    def chunk_document(self, record: Dict[str, Any]) -> List[Document]:
        documents: List[Document] = []
        metadata = {
            "type": record.get("type", ""),
            "source": record.get("source", ""),
            "question": record["question"],
        }

        if "category" in record:
            metadata["category"] = record["category"]
        if "section_title" in record:
            metadata["section_title"] = record["section_title"]

        full_text = f"Question: {record['question']}\nAnswer: {record['answer']}"
        token_count = self._count_tokens(full_text)

        if token_count <= self.max_tokens:
            documents.append(Document(page_content=full_text, metadata=metadata))
            return documents

        # Chunking path
        answer_text = record["answer"]
        if token_count > self.max_tokens * 2:
            chunks = self._smart_chunk_long_document(answer_text, record["question"])
        else:
            chunks = self.text_splitter.split_text(answer_text)

        for i, chunk in enumerate(chunks):
            chunk_text = f"Question: {record['question']}\nAnswer (Part {i+1}): {chunk}"
            chunk_metadata = metadata.copy()
            chunk_metadata["chunk_index"] = i
            chunk_metadata["total_chunks"] = len(chunks)
            documents.append(Document(page_content=chunk_text, metadata=chunk_metadata))

        return documents

    def _smart_chunk_long_document(self, text: str, question: str) -> List[str]:
        chunks: List[str] = []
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

        sentence_pattern = r"(?<=[.!?])\s+(?=[A-Z]|\d+\.)"
        paragraphs = text.split("\n\n")
        sentences: List[str] = []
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
        all_documents: List[Document] = []
        for record in records:
            all_documents.extend(self.chunk_document(record))
        return all_documents


class SkillPulseRAGSystem:
    """Complete RAG system for SkillPulse FAQ and Help documentation"""

    def __init__(
        self,
        openai_api_key: Optional[str] = None,
        persist_directory: str = "./chroma_db",
        collection_name: str = "skillpulse_faq_help",
        embedding_model: str = "text-embedding-3-small",
        chat_model: str = "gpt-4o",
        load_only: bool = False,
    ):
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
            raise ValueError(
                "OpenAI API key not found. Please set OPENAI_API_KEY environment variable or pass it directly."
            )

        self.chunker = SmartChunker(max_tokens=800, overlap_tokens=100) if not load_only else None
        self.embedding_model = None
        self.chat_model = None
        self.vectorstore = None
        self.rag_chain = None

        self._initialize_models()

    def _load_environment(self) -> None:
        env_paths = [
            Path.cwd() / ".env",
            Path(__file__).parent / ".env",
            Path(__file__).parent.parent.parent / ".env",
        ]
        for env_path in env_paths:
            if env_path.exists():
                load_dotenv(env_path)
                logger.info(f"Loaded environment from: {env_path}")
                break
        else:
            load_dotenv()

    def _initialize_models(self) -> None:
        try:
            self.embedding_model = OpenAIEmbeddings(
                model=self.embedding_model_name,
                openai_api_key=self.api_key,
                dimensions=1536,
            )
            self.chat_model = ChatOpenAI(
                model=self.chat_model_name,
                openai_api_key=self.api_key,
                temperature=0.1,
            )
            logger.info(" OpenAI models initialized successfully!")
            logger.info(f"Embedding model: {self.embedding_model_name}")
            logger.info(f"Chat model: {self.chat_model_name}")
        except Exception as e:
            logger.error(f" Error initializing OpenAI models: {e}")
            raise

    def _initialize_vectorstore(self) -> bool:
        try:
            os.makedirs(self.persist_directory, exist_ok=True)
            self.vectorstore = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embedding_model,
                persist_directory=self.persist_directory,
            )
            logger.info(" ChromaDB initialized successfully!")
            logger.info(f"Collection name: {self.collection_name}")
            logger.info(f"Persist directory: {self.persist_directory}")
            return True
        except Exception as e:
            logger.error(f" Error initializing ChromaDB: {e}")
            return False

    def load_data(self, data_source: str) -> List[Dict[str, Any]]:
        try:
            if data_source.endswith(".json"):
                with open(data_source, "r", encoding="utf-8") as file:
                    data = json.load(file)
                logger.info(f" Loaded {len(data)} records from {data_source}")
                return data
            else:
                return self._load_text_files(data_source)
        except FileNotFoundError:
            logger.error(f" Data file not found: {data_source}")
            return []
        except Exception as e:
            logger.error(f" Error loading data: {e}")
            return []

    def _load_text_files(self, directory_path: str) -> List[Dict[str, Any]]:
        documents: List[Dict[str, Any]] = []
        try:
            directory = Path(directory_path)
            if not directory.exists():
                logger.error(f" Directory not found: {directory_path}")
                return []

            txt_files = list(directory.glob("*.txt"))
            if not txt_files:
                logger.warning(f" No .txt files found in: {directory_path}")
                return []

            logger.info(f" Found {len(txt_files)} text files to process")
            for txt_file in txt_files:
                file_documents = self._process_text_file(txt_file)
                documents.extend(file_documents)
                logger.info(f" Processed {txt_file.name}: {len(file_documents)} sections")
            logger.info(
                f" Total loaded: {len(documents)} document sections from {len(txt_files)} files"
            )
            return documents
        except Exception as e:
            logger.error(f" Error loading text files: {e}")
            return []

    def _process_text_file(self, file_path: Path) -> List[Dict[str, Any]]:
        documents: List[Dict[str, Any]] = []
        try:
            with open(file_path, "r", encoding="utf-8") as file:
                content = file.read()
            file_name = file_path.stem
            if "faq" in file_name.lower():
                documents = self._process_faq_file(content, file_name)
            else:
                documents = self._process_general_file(content, file_name)
            return documents
        except Exception as e:
            logger.error(f"❌ Error processing file {file_path}: {e}")
            return []

    def _process_faq_file(self, content: str, source_file: str) -> List[Dict[str, Any]]:
        documents: List[Dict[str, Any]] = []
        lines = content.split("\n")
        current_question: Optional[str] = None
        current_answer: List[str] = []
        for line in lines:
            line = line.strip()
            if line.startswith("Q:"):
                if current_question and current_answer:
                    answer_text = "\n".join(current_answer).strip()
                    if answer_text:
                        documents.append(
                            {
                                "question": current_question,
                                "answer": answer_text,
                                "type": "faq",
                                "source": source_file,
                                "category": "FAQ",
                            }
                        )
                current_question = line[2:].strip()
                current_answer = []
            elif line.startswith("A:"):
                current_answer = [line[2:].strip()]
            elif current_question and line:
                if current_answer or not line.isupper():
                    current_answer.append(line)
        if current_question and current_answer:
            answer_text = "\n".join(current_answer).strip()
            if answer_text:
                documents.append(
                    {
                        "question": current_question,
                        "answer": answer_text,
                        "type": "faq",
                        "source": source_file,
                        "category": "FAQ",
                    }
                )
        return documents

    def _process_general_file(self, content: str, source_file: str) -> List[Dict[str, Any]]:
        documents: List[Dict[str, Any]] = []
        sections = self._split_into_sections(content)
        for i, (title, section_content) in enumerate(sections):
            if section_content.strip():
                question = self._generate_natural_question(title, section_content, source_file)
                documents.append(
                    {
                        "question": question,
                        "answer": section_content.strip(),
                        "type": "documentation",
                        "source": source_file,
                        "category": source_file.replace("_", " ").title(),
                        "section_title": title,
                    }
                )
        return documents

    def _split_into_sections(self, content: str) -> List[tuple]:
        sections: List[tuple] = []
        lines = content.split("\n")
        current_title = None
        current_content: List[str] = []
        i = 0
        while i < len(lines):
            line = lines[i].strip()
            if i + 1 < len(lines):
                next_line = lines[i + 1].strip()
                if next_line and all(c in "=-" for c in next_line) and len(next_line) >= 3:
                    if current_title is not None:
                        sections.append((current_title, "\n".join(current_content).strip()))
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
            sections.append((current_title, "\n".join(current_content).strip()))
        return sections

    def _process_help_file(self, content: str, source_file: str) -> List[Dict[str, Any]]:
        documents: List[Dict[str, Any]] = []
        sections = self._split_into_sections(content)
        for title, section_content in sections:
            if not section_content.strip():
                continue
            lines = section_content.split("\n")
            current_question: Optional[str] = None
            current_answer: List[str] = []
            for line in lines:
                line = line.strip()
                if line.startswith("How to ") and line.endswith(":"):
                    if current_question and current_answer:
                        answer_text = "\n".join(current_answer).strip()
                        if answer_text:
                            documents.append(
                                {
                                    "question": current_question,
                                    "answer": answer_text,
                                    "type": "help_procedure",
                                    "source": source_file,
                                    "category": title or "Help Center",
                                    "section_title": title,
                                }
                            )
                    current_question = line[:-1]
                    current_answer = []
                elif current_question and line:
                    current_answer.append(line)
                elif not current_question and line and not line.isupper():
                    if title:
                        question = self._generate_natural_question(title, section_content, source_file)
                        documents.append(
                            {
                                "question": question,
                                "answer": section_content.strip(),
                                "type": "help_general",
                                "source": source_file,
                                "category": title,
                                "section_title": title,
                            }
                        )
                    break
            if current_question and current_answer:
                answer_text = "\n".join(current_answer).strip()
                if answer_text:
                    documents.append(
                        {
                            "question": current_question,
                            "answer": answer_text,
                            "type": "help_procedure",
                            "source": source_file,
                            "category": title or "Help Center",
                            "section_title": title,
                        }
                    )
        return documents

    def _generate_natural_question(self, title: str, content: str, source_file: str) -> str:
        if not title:
            return f"What information is available in {source_file}?"
        title_lower = title.lower()
        if "leadership" in title_lower or "team" in title_lower:
            return "Who are the leadership team members at SkillPulse?"
        if "mission" in title_lower:
            return "What is SkillPulse's mission?"
        if "vision" in title_lower:
            return "What is SkillPulse's vision?"
        if "story" in title_lower or "history" in title_lower:
            return "What is the story behind SkillPulse?"
        if "pricing" in title_lower or "plan" in title_lower:
            return "What are SkillPulse's pricing plans?"
        if "contact" in title_lower:
            return "How can I contact SkillPulse?"
        if "privacy" in title_lower:
            return "What is SkillPulse's privacy policy?"
        if "terms" in title_lower:
            return "What are SkillPulse's terms and conditions?"
        return f"What should I know about {title_lower}?"

    def setup_vectorstore(self, data: List[Dict[str, Any]], force_rebuild: bool = False) -> bool:
        if not self._initialize_vectorstore():
            raise Exception("Failed to initialize vector store")
        try:
            current_count = self.vectorstore._collection.count()
            expected_count = len(data)
            logger.info(f"Current documents in collection: {current_count}")
            logger.info(f"Expected documents: {expected_count}")
            if current_count >= expected_count and not force_rebuild:
                logger.info(" Collection already has sufficient documents. Using existing data.")
                return True
            if force_rebuild and current_count > 0:
                logger.info(" Force rebuild requested. Clearing existing collection...")
                self.vectorstore.delete_collection()
                self._initialize_vectorstore()
            logger.info(" Processing documents with chunker...")
            documents = self.chunker.process_all_records(data)
            logger.info(f"Generated {len(documents)} document chunks from {len(data)} records")
            batch_size = 50
            for i in range(0, len(documents), batch_size):
                batch = documents[i : i + batch_size]
                self.vectorstore.add_documents(batch)
            final_count = self.vectorstore._collection.count()
            logger.info(f" Vector store setup complete! Total documents: {final_count}")
            return True
        except Exception as e:
            logger.error(f" Error setting up vector store: {e}")
            return False

    def initialize_rag_chain(self, k: int = 5) -> bool:
        if not self.vectorstore:
            raise Exception("Vector store not initialized. Call setup_vectorstore() first.")
        try:
            # Use explicit similarity search with a score threshold to ensure we're actually
            # retrieving semantically similar chunks from the vector DB
            self.retriever = self.vectorstore.as_retriever(
                search_type="similarity_score_threshold",
                search_kwargs={"k": k, "score_threshold": 0.2},
            )
            self.rag_chain = RetrievalQA.from_chain_type(
                llm=self.chat_model,
                chain_type="stuff",
                retriever=self.retriever,
                return_source_documents=True,
                chain_type_kwargs={"prompt": None},
            )
            logger.info(" RAG chain initialized successfully!")
            return True
        except Exception as e:
            logger.error(f" Error initializing RAG chain: {e}")
            return False

    def query(self, question: str) -> Dict[str, Any]:
        if not self.rag_chain:
            return {"error": "RAG system not initialized. Please contact administrator.", "answer": "", "sources": []}
        try:
            # Debug: peek at what the retriever would return
            top_docs = []
            try:
                if hasattr(self, 'retriever') and self.retriever:
                    top_docs = self.retriever.get_relevant_documents(question)
                    logger.info(f"Retriever returned {len(top_docs)} docs for query")
            except Exception as _:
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
                    "content_preview": (doc.page_content[:200] + "...") if len(doc.page_content) > 200 else doc.page_content,
                }
                sources.append(source)
            return {"answer": answer, "sources": sources, "source_count": len(sources)}
        except Exception as e:
            logger.error(f" Error in RAG query: {e}")
            return {
                "error": f"Error processing your question: {str(e)}",
                "answer": "I'm sorry, I encountered an error while trying to answer your question. Please try again later.",
                "sources": [],
            }

    def health_check(self) -> Dict[str, Any]:
        status = {
            "embedding_model": self.embedding_model is not None,
            "chat_model": self.chat_model is not None,
            "vectorstore": self.vectorstore is not None,
            "rag_chain": self.rag_chain is not None,
            "document_count": 0,
        }
        if self.vectorstore:
            try:
                status["document_count"] = self.vectorstore._collection.count()
            except Exception:
                status["document_count"] = -1
        status["ready"] = all(
            [status["embedding_model"], status["chat_model"], status["vectorstore"], status["rag_chain"], status["document_count"] > 0]
        )
        return status

    def is_database_initialized(self) -> bool:
        try:
            if not os.path.exists(self.persist_directory):
                return False
            temp_vectorstore = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embedding_model,
                persist_directory=self.persist_directory,
            )
            count = temp_vectorstore._collection.count()
            return count > 0
        except Exception as e:
            logger.warning(f"Could not check database status: {e}")
            return False

    def load_existing_database(self) -> bool:
        try:
            if not self.is_database_initialized():
                logger.error(" No existing database found. Please run initialization first.")
                return False
            if not self._initialize_vectorstore():
                return False
            if not self.initialize_rag_chain():
                return False
            document_count = self.vectorstore._collection.count()
            logger.info(f" Loaded existing database with {document_count} documents")
            return True
        except Exception as e:
            logger.error(f" Error loading existing database: {e}")
            return False

    def initialize_database(self, data: List[Dict[str, Any]], force_rebuild: bool = False) -> bool:
        try:
            if not self.setup_vectorstore(data, force_rebuild=force_rebuild):
                logger.error(" Vector store setup failed.")
                return False
            if not self.initialize_rag_chain():
                logger.error(" RAG chain initialization failed.")
                return False
            logger.info(" Database initialization complete!")
            return True
        except Exception as e:
            logger.error(f" Database initialization failed: {e}")
            return False


# Global instance helpers (kept for compatibility with initialize scripts)
rag_system_instance: Optional[SkillPulseRAGSystem] = None


def initialize_rag_system(data_source: str = "docs/", force_rebuild: bool = False) -> bool:
    global rag_system_instance
    try:
        logger.info(" Initializing SkillPulse RAG System (with data processing)...")
        rag_system_instance = SkillPulseRAGSystem(load_only=False)
        data = rag_system_instance.load_data(data_source)
        if not data:
            logger.error(" No data loaded. RAG system initialization failed.")
            return False
        if not rag_system_instance.initialize_database(data, force_rebuild=force_rebuild):
            logger.error(" Database initialization failed.")
            return False
        logger.info(" RAG System initialization complete!")
        return True
    except Exception as e:
        logger.error(f" Failed to initialize RAG system: {e}")
        rag_system_instance = None
        return False


def load_rag_system() -> bool:
    global rag_system_instance
    try:
        logger.info(" Loading existing SkillPulse RAG System...")
        rag_system_instance = SkillPulseRAGSystem(load_only=True)
        if not rag_system_instance.is_database_initialized():
            logger.error(" No existing database found. Please run initialization first.")
            logger.info(" Run: python initialize_rag_database.py")
            return False
        if not rag_system_instance.load_existing_database():
            logger.error(" Failed to load existing database.")
            return False
        logger.info(" RAG System loaded successfully!")
        return True
    except Exception as e:
        logger.error(f" Failed to load RAG system: {e}")
        rag_system_instance = None
        return False


def get_answer(question: str) -> Dict[str, Any]:
    global rag_system_instance
    if not rag_system_instance:
        return {
            "error": "RAG system not initialized",
            "answer": "I'm sorry, the knowledge system is not available right now. Please try again later.",
            "sources": [],
        }
    return rag_system_instance.query(question)


def get_system_status() -> Dict[str, Any]:
    global rag_system_instance
    if not rag_system_instance:
        return {"ready": False, "error": "RAG system not initialized"}
    return rag_system_instance.health_check()


# Enhanced system (inherits from base)
from langchain.prompts import PromptTemplate
from langchain.memory import ConversationBufferWindowMemory
from langchain.chains import ConversationalRetrievalChain


class EnhancedRAGSystem(SkillPulseRAGSystem):
    """Enhanced RAG system with custom prompt and optional conversation memory"""

    def __init__(self, use_conversation_memory: bool = True, memory_window: int = 20, **kwargs):
        super().__init__(**kwargs)
        self.use_conversation_memory = use_conversation_memory
        self.memory_window = memory_window
        self.memory: Optional[ConversationBufferWindowMemory] = None
        self.custom_prompt = self._create_custom_prompt()

        if hasattr(self, "load_only") and self.load_only:
            if self._initialize_vectorstore():
                self.initialize_rag_chain()
                logger.info("✅ Enhanced RAG system ready with existing database!")

    def _create_custom_prompt(self) -> PromptTemplate:
        template = (
            "You are a helpful customer support assistant for SkillPulse, a video communication and presentation "
            "skills training platform. Your role is to assist users with questions about SkillPulse's features, "
            "functionality, and services.\n\n"
            "ABOUT SKILLPULSE:\n"
            "- SkillPulse is a video-based communication training platform\n"
            "- It helps users improve their presentation and communication skills\n"
            "- Features include video recording, AI-powered analysis, team management, and course assignments\n"
            "- Used by individuals, teams, and organizations for skill development\n\n"
            "YOUR GUIDELINES:\n"
            "1. ACCURACY: Only provide information based on the context documents provided. Never make up or invent "
            "features, procedures, or information not explicitly mentioned in the documentation.\n\n"
            "2. TONE: Be friendly, professional, and helpful. Use a conversational yet informative tone.\n\n"
            "3. STRUCTURE: Give clear, step-by-step instructions when explaining procedures; use lists for steps.\n\n"
            "4. LIMITATIONS: If you cannot find the answer, say so politely and suggest contacting SkillPulse support.\n\n"
            "5. COMPLETENESS: Provide comprehensive answers that address the user's question fully.\n\n"
            "CONTEXT DOCUMENTS:\n{context}\n\nUSER QUESTION: {question}\n\nRESPONSE:\n"
            "Based on the SkillPulse documentation, here's what I can help you with:"
        )
        return PromptTemplate(template=template, input_variables=["context", "question"])

    def _create_conversational_prompt(self) -> PromptTemplate:
        template = (
            "You are a helpful customer support assistant for SkillPulse. You maintain context from our previous "
            "conversation to provide better assistance.\n\n"
            "ABOUT SKILLPULSE:\n- SkillPulse is a video-based communication training platform\n"
            "- It helps users improve their presentation and communication skills\n"
            "- Features include video recording, AI-powered analysis, team management, and course assignments\n"
            "- Used by individuals, teams, and organizations for skill development\n\n"
            "YOUR GUIDELINES:\n1. ACCURACY: Only provide information based on the context documents and our conversation history.\n"
            "2. TONE: Be friendly, professional, and helpful. Reference previous conversation when relevant.\n"
            "3. CONTEXT AWARENESS: Use chat history for more personalized responses.\n"
            "4. STRUCTURE: Provide clear, actionable info with steps when needed.\n\n"
            "CONVERSATION HISTORY:\n{chat_history}\n\nCONTEXT DOCUMENTS:\n{context}\n\nUSER QUESTION: {question}\n\nRESPONSE:\n"
            "Based on our conversation and the SkillPulse documentation:"
        )
        return PromptTemplate(
            template=template, input_variables=["chat_history", "context", "question"]
        )

    def initialize_rag_chain(self, k: int = 5) -> bool:
        if not self.chat_model or not self.vectorstore:
            logger.error("Models and vectorstore must be initialized first")
            return False
        try:
            retriever = self.vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": k})
            if self.use_conversation_memory:
                self.memory = ConversationBufferWindowMemory(
                    k=self.memory_window, memory_key="chat_history", return_messages=True, output_key="answer"
                )
                self.rag_chain = ConversationalRetrievalChain.from_llm(
                    llm=self.chat_model,
                    retriever=retriever,
                    memory=self.memory,
                    return_source_documents=True,
                    combine_docs_chain_kwargs={"prompt": self._create_conversational_prompt()},
                    verbose=True,
                )
                logger.info("🧠 Conversational RAG chain with memory initialized!")
            else:
                self.rag_chain = RetrievalQA.from_chain_type(
                    llm=self.chat_model,
                    chain_type="stuff",
                    retriever=retriever,
                    return_source_documents=True,
                    chain_type_kwargs={"prompt": self.custom_prompt},
                )
                logger.info("🔗 Standard RAG chain with custom prompt initialized!")
            return True
        except Exception as e:
            logger.error(f"Error initializing enhanced RAG chain: {e}")
            return False

    def query(self, question: str) -> Dict[str, Any]:
        if not self.rag_chain:
            return {
                "answer": "I'm sorry, but I'm not properly initialized yet. Please contact SkillPulse support.",
                "error": "RAG system not initialized",
                "sources": [],
            }
        try:
            if self.use_conversation_memory:
                result = self.rag_chain({"question": question})
            else:
                result = self.rag_chain({"query": question})
            response: Dict[str, Any] = {
                "answer": result.get("answer", result.get("result", "I apologize, but I couldn't generate a response.")),
                "sources": [],
            }
            if "source_documents" in result:
                sources: List[Dict[str, Any]] = []
                for doc in result["source_documents"]:
                    sources.append({
                        "content": (doc.page_content[:200] + "...") if len(doc.page_content) > 200 else doc.page_content,
                        "metadata": doc.metadata,
                    })
                response["sources"] = sources
                response["source_count"] = len(sources)
            return response
        except Exception as e:
            logger.error(f"Query error: {e}")
            return {
                "answer": "I apologize, but I encountered an error while processing your question. Please try again or contact SkillPulse support if the issue persists.",
                "error": str(e),
                "sources": [],
            }

    def clear_memory(self) -> None:
        if self.memory:
            self.memory.clear()
            logger.info("Conversation memory cleared")

    def get_conversation_history(self):
        if self.memory:
            return self.memory.chat_memory.messages
        return []



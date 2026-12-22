from sqlalchemy import Column, String, Float, Integer, DateTime, Text, JSON, ForeignKey, Boolean
from sqlalchemy.orm import declarative_base, relationship
from datetime import datetime
import uuid

Base = declarative_base()


def _uuid():
    return str(uuid.uuid4())


class Document(Base):
    __tablename__ = "documents"

    id          = Column(String, primary_key=True, default=_uuid)
    filename    = Column(String, nullable=False)
    display_name = Column(String, nullable=False)
    company     = Column(String)
    report_type = Column(String)       # annual_report, 10k, earnings, etc.
    fiscal_year = Column(String)
    page_count  = Column(Integer)
    chunk_count = Column(Integer)
    status      = Column(String, default="pending")  # pending, processing, ready, failed
    error_msg   = Column(Text)
    version     = Column(Integer, default=1)
    kpis        = Column(JSON)         # auto-extracted: revenue, net_income, eps, etc.
    created_at  = Column(DateTime, default=datetime.utcnow)
    updated_at  = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    chunks      = relationship("Chunk", back_populates="document", cascade="all, delete-orphan")
    conversations = relationship("Conversation", back_populates="document")


class Chunk(Base):
    __tablename__ = "chunks"

    id           = Column(String, primary_key=True, default=_uuid)
    document_id  = Column(String, ForeignKey("documents.id"), nullable=False)
    chroma_id    = Column(String, unique=True)
    content      = Column(Text, nullable=False)
    page_number  = Column(Integer)
    section      = Column(String)      # section header this chunk belongs to
    chunk_type   = Column(String)      # text, table, chart_description
    parent_id    = Column(String, ForeignKey("chunks.id"))  # hierarchical
    quality_score = Column(Float)
    token_count  = Column(Integer)
    created_at   = Column(DateTime, default=datetime.utcnow)

    document     = relationship("Document", back_populates="chunks")


class Conversation(Base):
    __tablename__ = "conversations"

    id           = Column(String, primary_key=True, default=_uuid)
    document_id  = Column(String, ForeignKey("documents.id"))
    title        = Column(String)
    created_at   = Column(DateTime, default=datetime.utcnow)

    document     = relationship("Document", back_populates="conversations")
    messages     = relationship("Message", back_populates="conversation", cascade="all, delete-orphan")


class Message(Base):
    __tablename__ = "messages"

    id              = Column(String, primary_key=True, default=_uuid)
    conversation_id = Column(String, ForeignKey("conversations.id"), nullable=False)
    role            = Column(String, nullable=False)  # user, assistant
    content         = Column(Text, nullable=False)
    citations       = Column(JSON)        # [{page, section, text, chunk_id}]
    agent_trace     = Column(JSON)        # [{thought, action, observation}]
    ragas_scores    = Column(JSON)        # {faithfulness, relevance, precision, recall}
    tokens_used     = Column(Integer)
    latency_ms      = Column(Integer)
    cached          = Column(Boolean, default=False)
    created_at      = Column(DateTime, default=datetime.utcnow)

    conversation    = relationship("Conversation", back_populates="messages")


class RagExperiment(Base):
    __tablename__ = "rag_experiments"

    id              = Column(String, primary_key=True, default=_uuid)
    mlflow_run_id   = Column(String, unique=True)
    name            = Column(String)
    chunk_size      = Column(Integer)
    chunk_overlap   = Column(Integer)
    top_k_retrieve  = Column(Integer)
    top_k_rerank    = Column(Integer)
    embedding_model = Column(String)
    reranker_enabled = Column(Boolean, default=True)
    hyde_enabled    = Column(Boolean, default=True)
    avg_faithfulness = Column(Float)
    avg_relevance   = Column(Float)
    avg_precision   = Column(Float)
    avg_recall      = Column(Float)
    created_at      = Column(DateTime, default=datetime.utcnow)


class UserFeedback(Base):
    __tablename__ = "user_feedback"

    id          = Column(String, primary_key=True, default=_uuid)
    message_id  = Column(String, ForeignKey("messages.id"))
    rating      = Column(Integer)   # 1 (thumbs up) or -1 (thumbs down)
    comment     = Column(Text)
    created_at  = Column(DateTime, default=datetime.utcnow)

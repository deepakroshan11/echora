"""
models.py — SQLite job tracking via SQLAlchemy.
Table is created with CREATE TABLE IF NOT EXISTS on app startup.
ALTER TABLE is used to safely add new columns to existing databases.
"""
import os
import uuid
from datetime import datetime
from sqlalchemy import create_engine, Column, String, DateTime, text
from sqlalchemy.orm import DeclarativeBase, sessionmaker

DB_PATH = os.environ.get("DB_PATH", "shortsdub.db")
DATABASE_URL = f"sqlite:///{DB_PATH}"

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    pass


class Job(Base):
    __tablename__ = "jobs"

    id              = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    status          = Column(String, nullable=False, default="queued")   # queued|processing|complete|error
    stage           = Column(String, nullable=True)   # human-readable pipeline stage label
    source_lang     = Column(String, nullable=False, default="auto")   # detected by Whisper (updated during transcription)
    target_lang     = Column(String, nullable=False)
    video_path      = Column(String, nullable=True)
    output_path     = Column(String, nullable=True)
    error_message   = Column(String, nullable=True)
    detected_gender = Column(String, nullable=True)   # kept for backwards compat
    target_gender   = Column(String, nullable=True)   # kept for backwards compat
    acoustic_meta   = Column(String, nullable=True)   # JSON blob
    transcript      = Column(String, nullable=True)   # what the speaker said (Whisper)
    translated_text = Column(String, nullable=True)   # what the dub says
    work_state      = Column(String, nullable=True)   # JSON: script + file paths while a job waits for review
    created_at      = Column(DateTime, default=datetime.utcnow)
    completed_at    = Column(DateTime, nullable=True)


def init_db():
    """Create tables if they don't exist. Add new columns to existing DBs."""
    Base.metadata.create_all(bind=engine)
    with engine.connect() as conn:
        new_columns = [
            "detected_gender VARCHAR",
            "target_gender VARCHAR",
            "acoustic_meta VARCHAR",
            "stage VARCHAR",
            "transcript VARCHAR",
            "translated_text VARCHAR",
            "work_state VARCHAR",
        ]
        for col_def in new_columns:
            col_name = col_def.split()[0]
            try:
                conn.execute(text(f"ALTER TABLE jobs ADD COLUMN {col_name} {col_def.split(None, 1)[1]};"))
                conn.commit()
            except Exception:
                pass  # Column already exists


def get_db():
    """Dependency-injection helper for FastAPI routes."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def create_job(
    db, target_lang: str, video_path: str, target_gender: str = "auto", source_lang: str = "auto",
) -> Job:
    job = Job(
        id=str(uuid.uuid4()),
        status="queued",
        stage="queued",
        source_lang=source_lang or "auto",   # 'auto' is replaced by Whisper's detected language
        target_lang=target_lang,
        video_path=video_path,
        target_gender=target_gender,
    )
    db.add(job)
    db.commit()
    db.refresh(job)
    return job


def get_job(db, job_id: str) -> Job | None:
    return db.query(Job).filter(Job.id == job_id).first()


def update_job(db, job_id: str, **kwargs):
    db.query(Job).filter(Job.id == job_id).update(kwargs)
    db.commit()

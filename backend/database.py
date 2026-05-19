"""
Database configuration and session management.
"""

import os
import logging
from typing import Generator
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.pool import StaticPool

from backend.models import Base


logger = logging.getLogger(__name__)


def get_database_url() -> str:
    """Get database URL from environment or use SQLite default."""
    db_url = os.getenv("DATABASE_URL")
    
    if db_url:
        logger.info(f"Using database: {db_url.split('@')[0] if '@' in db_url else db_url[:30]}...")
        return db_url
    
    # Default SQLite database
    db_path = os.path.join(os.path.dirname(__file__), "..", "invoice.db")
    db_url = f"sqlite:///{db_path}"
    logger.info(f"Using default SQLite database: {db_path}")
    return db_url


def create_db_engine():
    """
    Create SQLAlchemy engine.
    
    Returns:
        SQLAlchemy Engine
    """
    db_url = get_database_url()
    
    # SQLite specific settings
    if "sqlite" in db_url:
        engine = create_engine(
            db_url,
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
            echo=os.getenv("FASTAPI_DEBUG") == "true"
        )
    else:
        # PostgreSQL or other databases
        engine = create_engine(
            db_url,
            pool_pre_ping=True,
            echo=os.getenv("FASTAPI_DEBUG") == "true"
        )
    
    return engine


# Create engine and session factory
engine = create_db_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db():
    """Initialize database tables."""
    logger.info("Creating database tables...")
    Base.metadata.create_all(bind=engine)
    logger.info("Database initialization completed")


def get_db() -> Generator[Session, None, None]:
    """
    Dependency injection for database session.
    
    Yields:
        Database session
    """
    db = SessionLocal()
    try:
        yield db
    except Exception as e:
        logger.error(f"Database session error: {e}")
        db.rollback()
        raise
    finally:
        db.close()


def check_db_connection() -> bool:
    """
    Check database connectivity.
    
    Returns:
        True if connection successful, False otherwise
    """
    try:
        with engine.connect() as connection:
            logger.info("Database connection successful")
            return True
    except Exception as e:
        logger.error(f"Database connection failed: {e}")
        return False

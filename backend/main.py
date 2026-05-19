"""
FastAPI application for German invoice OCR and LLM extraction.
Main entry point for the REST API.
"""

# Disable oneDNN/MKLDNN at process start to avoid paddle oneDNN runtime issues
# These must be set before importing paddle/paddleocr/paddlex so they take effect.
import os
os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("PADDLE_WITH_ONEDNN", "0")
# Early logging and environment configuration: suppress Paddle/PaddleOCR
# verbose output before any modules (like backend.ocr_engine) are imported.
import logging
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("PADDLEOCR_LOG_LEVEL", "WARNING")

# Configure basic logging early so downstream imports don't emit DEBUG logs.
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
# Quiet known noisy loggers
for _name in ("ppocr", "paddle", "paddleocr", "paddlepaddle"):
    logging.getLogger(_name).setLevel(logging.WARNING)

import shutil
import uuid
from datetime import datetime
from typing import Optional, List, Dict
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, Depends, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session

from backend.models import (
    ExtractionResponse, HealthCheckResponse, ErrorResponse,
    InvoiceRecord, OCRResult, InvoiceData, ExtractionInsight
)
from backend.database import get_db, init_db, check_db_connection
from backend.ocr_engine import get_ocr_processor, close_ocr_processor
from backend.llm_engine import get_ollama_client


logger = logging.getLogger(__name__)


def _compute_confidence_scores(
    ocr_result: Optional[OCRResult],
    analysis: Optional[ExtractionInsight],
) -> Dict[str, Optional[float]]:
    """Compute OCR, LLM, and end-to-end pipeline confidence scores."""
    ocr_conf = None
    if ocr_result and ocr_result.confidence is not None:
        ocr_conf = max(0.0, min(float(ocr_result.confidence), 1.0))

    llm_conf = None
    if analysis and analysis.field_confidences:
        scores = [
            max(0.0, min(float(item.confidence), 1.0))
            for item in analysis.field_confidences
            if item.confidence is not None and not getattr(item, "is_missing", False)
        ]
        if scores:
            llm_conf = sum(scores) / len(scores)

    # Penalize pipeline confidence if validation warnings exist.
    warning_penalty = 0.0
    if analysis and analysis.validation_notes:
        warning_penalty = min(0.25, 0.05 * len(analysis.validation_notes))

    # Fallback when one side is missing.
    if ocr_conf is not None and llm_conf is not None:
        pipeline_conf = (0.4 * ocr_conf) + (0.6 * llm_conf) - warning_penalty
    elif llm_conf is not None:
        pipeline_conf = llm_conf - warning_penalty
    elif ocr_conf is not None:
        pipeline_conf = ocr_conf - warning_penalty
    else:
        pipeline_conf = None

    if pipeline_conf is not None:
        pipeline_conf = max(0.0, min(pipeline_conf, 1.0))

    return {
        "ocr_confidence_score": ocr_conf,
        "llm_confidence_score": llm_conf,
        "pipeline_confidence_score": pipeline_conf,
    }


def _ensure_windows_runtime_dlls() -> None:
    """Ensure Windows runtime DLL aliases exist inside the active conda env."""
    if os.name != "nt":
        return

    conda_prefix = os.environ.get("CONDA_PREFIX")
    if not conda_prefix:
        return

    library_bin = Path(conda_prefix) / "Library" / "bin"
    source = library_bin / "zlib.dll"
    target = library_bin / "zlibwapi.dll"

    if source.exists() and not target.exists():
        try:
            shutil.copyfile(source, target)
            logger.info("Created Windows compatibility DLL alias: %s -> %s", source.name, target.name)
        except Exception as exc:
            logger.warning("Failed to create zlibwapi.dll alias: %s", exc)


# ============================================================================
# FastAPI App Setup
# ============================================================================

app = FastAPI(
    title="German Invoice OCR + LLM",
    description="API for extracting structured data from German invoices using OCR and LLM",
    version="1.0.0",
    docs_url="/docs",
    openapi_url="/openapi.json"
)

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Create logs directory
os.makedirs("logs", exist_ok=True)
os.makedirs("data/uploads", exist_ok=True)
os.makedirs("data/results", exist_ok=True)


# ============================================================================
# Startup and Shutdown Events
# ============================================================================

@app.on_event("startup")
async def startup_event():
    """Initialize app on startup."""
    logger.info("=" * 60)
    logger.info("Starting German Invoice OCR + LLM Application")
    logger.info("=" * 60)

    _ensure_windows_runtime_dlls()
    
    # Initialize database
    try:
        init_db()
        logger.info("✓ Database initialized")
    except Exception as e:
        logger.error(f"✗ Database initialization failed: {e}")
    
    # Initialize OCR processor
    try:
        ocr_processor = get_ocr_processor(
            languages=os.getenv("OCR_LANG", "de,en").split(","),
            use_gpu=os.getenv("OCR_USE_GPU", "true").lower() == "true"
        )
        if ocr_processor.is_available:
            logger.info("✓ OCR processor initialized")
        else:
            logger.warning("⚠ OCR processor may not be available")
    except Exception as e:
        logger.error(f"✗ OCR initialization failed: {e}")
    
    # Initialize LLM client
    try:
        llm_client = get_ollama_client(
            host=os.getenv("OLLAMA_HOST", "http://localhost:11434"),
            model=os.getenv("OLLAMA_MODEL", "mistral"),
            temperature=float(os.getenv("LLM_TEMPERATURE", "0.0")),
            top_p=float(os.getenv("LLM_TOP_P", "0.9")),
            max_tokens=int(os.getenv("LLM_MAX_TOKENS", "1000")),
            seed=int(os.getenv("LLM_SEED", "42")),
        )
        if llm_client.is_available:
            logger.info("✓ LLM (Ollama) initialized")
        else:
            logger.warning("⚠ LLM service may not be available")
    except Exception as e:
        logger.error(f"✗ LLM initialization failed: {e}")
    
    logger.info("Application startup completed")


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown."""
    logger.info("Shutting down application...")
    close_ocr_processor()
    logger.info("Application shutdown completed")


# ============================================================================
# Health Check Endpoint
# ============================================================================

@app.get("/health", response_model=HealthCheckResponse, tags=["System"])
async def health_check() -> HealthCheckResponse:
    """
    Check application and dependencies health status.
    
    Returns:
        HealthCheckResponse with status of all components
    """
    ocr_available = False
    llm_available = False
    db_available = False
    
    try:
        ocr_processor = get_ocr_processor()
        ocr_available = ocr_processor.is_available
    except Exception as e:
        logger.warning(f"OCR health check failed: {e}")
    
    try:
        llm_client = get_ollama_client()
        llm_available = llm_client.is_available
    except Exception as e:
        logger.warning(f"LLM health check failed: {e}")
    
    db_available = check_db_connection()
    
    # Determine overall status
    if all([ocr_available, llm_available, db_available]):
        status = "ok"
    elif any([ocr_available, llm_available, db_available]):
        status = "degraded"
    else:
        status = "error"
    
    return HealthCheckResponse(
        status=status,
        ocr_available=ocr_available,
        llm_available=llm_available,
        database_available=db_available
    )


# ============================================================================
# Invoice Extraction Endpoints
# ============================================================================

@app.post("/extract-invoice", response_model=ExtractionResponse, tags=["Extraction"])
async def extract_invoice(
    file: UploadFile = File(...),
    user_id: Optional[str] = Query(None),
    batch_id: Optional[str] = Query(None),
    db: Session = Depends(get_db)
) -> ExtractionResponse:
    """
    Extract invoice data from uploaded file (PDF or image).
    
    Args:
        file: Invoice file (PDF, JPG, PNG)
        user_id: Optional user ID for tracking
        batch_id: Optional batch processing ID
        db: Database session
        
    Returns:
        ExtractionResponse with extracted invoice data
    """
    extraction_id = str(uuid.uuid4())
    start_time = datetime.utcnow()
    
    logger.info(f"Starting extraction: {extraction_id}")
    
    try:
        # Validate file
        allowed_types = os.getenv("ALLOWED_FILE_TYPES", "pdf,jpg,jpeg,png").split(",")
        file_ext = Path(file.filename).suffix.lower().lstrip(".")
        
        if file_ext not in allowed_types:
            error_msg = f"File type .{file_ext} not allowed"
            logger.error(f"[{extraction_id}] {error_msg}")
            raise HTTPException(status_code=400, detail=error_msg)
        
        # Validate file size
        max_size_mb = int(os.getenv("MAX_UPLOAD_SIZE_MB", "50"))
        file.file.seek(0, 2)  # Seek to end
        file_size_mb = file.file.tell() / (1024 * 1024)
        file.file.seek(0)  # Reset to start
        
        if file_size_mb > max_size_mb:
            error_msg = f"File size ({file_size_mb:.1f}MB) exceeds limit ({max_size_mb}MB)"
            logger.error(f"[{extraction_id}] {error_msg}")
            raise HTTPException(status_code=413, detail=error_msg)
        
        # Save uploaded file
        upload_path = f"data/uploads/{extraction_id}_{file.filename}"
        os.makedirs(os.path.dirname(upload_path), exist_ok=True)
        
        with open(upload_path, "wb") as f:
            content = await file.read()
            f.write(content)
        
        logger.info(f"[{extraction_id}] File saved: {upload_path}")
        
        # Get OCR processor
        ocr_processor = get_ocr_processor()
        if not ocr_processor.is_available:
            raise RuntimeError("OCR processor not available")
        
        # Extract text from file
        if file_ext == "pdf":
            ocr_result = ocr_processor.extract_from_pdf(upload_path)
        else:
            import cv2
            image = cv2.imread(upload_path)
            text, confidence, blocks = ocr_processor.extract_text_from_image(image, include_blocks=True)
            ocr_result = OCRResult(
                raw_text=text,
                confidence=confidence,
                page_count=1,
                processing_time_ms=0,
                text_blocks=blocks,
            )
        
        logger.info(f"[{extraction_id}] OCR extraction completed: {ocr_result.page_count} pages")
        
        # Get LLM client
        llm_client = get_ollama_client()
        if not llm_client.is_available:
            raise RuntimeError("LLM service not available")
        
        # Extract structured fields
        invoice_data, analysis, extraction_errors = llm_client.extract_fields(ocr_result.raw_text)
        
        if invoice_data:
            logger.info(f"[{extraction_id}] LLM extraction successful")
        else:
            logger.warning(f"[{extraction_id}] LLM extraction failed: {extraction_errors}")
        
        # Calculate confidence scores (OCR / LLM / Pipeline)
        scores = _compute_confidence_scores(ocr_result, analysis)
        confidence_score = scores["pipeline_confidence_score"]
        
        # Save to database
        extraction_data = {
            "invoice_data": invoice_data.dict() if invoice_data else None,
            "analysis": analysis.dict() if analysis else None,
            "ocr_result": ocr_result.dict(),
            "scores": scores,
        }
        
        db_record = InvoiceRecord(
            id=extraction_id,
            file_name=file.filename,
            ocr_text=ocr_result.raw_text[:10000],  # Limit storage
            extracted_data=extraction_data,
            extraction_status="success" if invoice_data else "partial",
            confidence_score=confidence_score,
            processing_time_ms=(datetime.utcnow() - start_time).total_seconds() * 1000,
            error_message="; ".join(extraction_errors) if extraction_errors else None,
            user_id=user_id,
            batch_id=batch_id
        )
        db.add(db_record)
        db.commit()
        
        logger.info(f"[{extraction_id}] Data saved to database")
        
        processing_time_ms = (datetime.utcnow() - start_time).total_seconds() * 1000
        
        return ExtractionResponse(
            extraction_id=extraction_id,
            status="success" if invoice_data else "partial",
            invoice_data=invoice_data,
            ocr_result=ocr_result,
            analysis=analysis,
            errors=extraction_errors,
            confidence_score=confidence_score,
            ocr_confidence_score=scores["ocr_confidence_score"],
            llm_confidence_score=scores["llm_confidence_score"],
            pipeline_confidence_score=scores["pipeline_confidence_score"],
            processing_time_ms=processing_time_ms
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[{extraction_id}] Extraction failed: {e}", exc_info=True)
        
        # Save failure to database
        try:
            processing_time_ms = (datetime.utcnow() - start_time).total_seconds() * 1000
            db_record = InvoiceRecord(
                id=extraction_id,
                file_name=file.filename,
                extraction_status="failed",
                error_message=str(e),
                processing_time_ms=processing_time_ms,
                user_id=user_id,
                batch_id=batch_id
            )
            db.add(db_record)
            db.commit()
        except Exception as db_err:
            logger.error(f"Failed to save error to database: {db_err}")
        
        raise HTTPException(status_code=500, detail=f"Extraction failed: {str(e)}")


@app.get("/extraction/{extraction_id}", response_model=ExtractionResponse, tags=["Extraction"])
async def get_extraction(
    extraction_id: str,
    db: Session = Depends(get_db)
) -> ExtractionResponse:
    """
    Retrieve extraction result by ID.
    
    Args:
        extraction_id: Extraction ID
        db: Database session
        
    Returns:
        ExtractionResponse with stored result
    """
    record = db.query(InvoiceRecord).filter(
        InvoiceRecord.id == extraction_id
    ).first()
    
    if not record:
        raise HTTPException(status_code=404, detail="Extraction not found")
    
    invoice_data = None
    analysis = None
    ocr_result = None
    persisted_scores = {}
    if record.extracted_data:
        try:
            payload = record.extracted_data
            if isinstance(payload, dict) and "invoice_data" in payload:
                invoice_payload = payload.get("invoice_data") or {}
                analysis_payload = payload.get("analysis") or None
                ocr_payload = payload.get("ocr_result") or None
                persisted_scores = payload.get("scores") or {}
            else:
                invoice_payload = payload or {}
                analysis_payload = None
                ocr_payload = None

            if invoice_payload:
                invoice_data = InvoiceData(**invoice_payload)
            if analysis_payload:
                analysis = ExtractionInsight(**analysis_payload)
            if ocr_payload:
                ocr_result = OCRResult(**ocr_payload)
        except Exception as e:
            logger.warning(f"Failed to reconstruct InvoiceData: {e}")

    # Always recompute with current formula for consistency, then fill gaps from persisted scores.
    computed_scores = _compute_confidence_scores(ocr_result, analysis)
    scores = {
        "ocr_confidence_score": computed_scores.get("ocr_confidence_score"),
        "llm_confidence_score": computed_scores.get("llm_confidence_score"),
        "pipeline_confidence_score": computed_scores.get("pipeline_confidence_score"),
    }
    for key in ("ocr_confidence_score", "llm_confidence_score", "pipeline_confidence_score"):
        if scores.get(key) is None and key in persisted_scores:
            scores[key] = persisted_scores.get(key)
    
    return ExtractionResponse(
        extraction_id=extraction_id,
        status=record.extraction_status,
        invoice_data=invoice_data,
        ocr_result=ocr_result,
        analysis=analysis,
        errors=[record.error_message] if record.error_message else [],
        confidence_score=scores.get("pipeline_confidence_score", record.confidence_score),
        ocr_confidence_score=scores.get("ocr_confidence_score", ocr_result.confidence if ocr_result else None),
        llm_confidence_score=scores.get("llm_confidence_score"),
        pipeline_confidence_score=scores.get("pipeline_confidence_score", record.confidence_score),
        processing_time_ms=record.processing_time_ms,
        created_at=record.created_at,
        updated_at=record.updated_at
    )


@app.get("/extractions", tags=["Extraction"])
async def list_extractions(
    skip: int = Query(0, ge=0),
    limit: int = Query(10, ge=1, le=100),
    status: Optional[str] = Query(None),
    user_id: Optional[str] = Query(None),
    batch_id: Optional[str] = Query(None),
    db: Session = Depends(get_db)
):
    """
    List extraction records with pagination and filtering.
    """
    query = db.query(InvoiceRecord)
    
    if status:
        query = query.filter(InvoiceRecord.extraction_status == status)
    if user_id:
        query = query.filter(InvoiceRecord.user_id == user_id)
    if batch_id:
        query = query.filter(InvoiceRecord.batch_id == batch_id)
    
    total = query.count()
    records = query.order_by(InvoiceRecord.created_at.desc()).offset(skip).limit(limit).all()
    
    return {
        "total": total,
        "skip": skip,
        "limit": limit,
        "records": [
            {
                "extraction_id": r.id,
                "file_name": r.file_name,
                "status": r.extraction_status,
                "confidence_score": r.confidence_score,
                "processing_time_ms": r.processing_time_ms,
                "created_at": r.created_at.isoformat(),
                "updated_at": r.updated_at.isoformat()
            }
            for r in records
        ]
    }


# ============================================================================
# Frontend - Serve static files
# ============================================================================

# Mount frontend static files if they exist
frontend_path = Path(__file__).parent.parent / "frontend"
if frontend_path.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_path)), name="static")


@app.get("/", tags=["Frontend"])
async def serve_frontend():
    """Serve frontend index.html"""
    index_path = frontend_path / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return {"message": "Frontend not available, use /docs for API documentation"}


# ============================================================================
# Root Endpoint
# ============================================================================

@app.get("/api", tags=["System"])
async def api_info():
    """Get API information."""
    return {
        "name": "German Invoice OCR + LLM API",
        "version": "1.0.0",
        "description": "Extract structured data from German invoices",
        "endpoints": {
            "health": "/health",
            "extract": "/extract-invoice",
            "get_result": "/extraction/{extraction_id}",
            "list_results": "/extractions",
            "api_docs": "/docs",
            "openapi": "/openapi.json"
        }
    }


# ============================================================================
# Error Handlers
# ============================================================================

@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Handle HTTP exceptions."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.detail,
            "error_code": f"HTTP_{exc.status_code}",
            "timestamp": datetime.utcnow().isoformat()
        }
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host=os.getenv("FASTAPI_HOST", "0.0.0.0"),
        port=int(os.getenv("FASTAPI_PORT", 8000)),
        reload=os.getenv("FASTAPI_DEBUG", "false").lower() == "true"
    )

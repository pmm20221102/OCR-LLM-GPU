"""
Pydantic models for invoice data extraction and API responses.
Includes German invoice field definitions (DIN 5008 standard).
"""

from datetime import datetime
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field, validator


# ============================================================================
# Invoice Data Models (Output from LLM extraction)
# ============================================================================

class CompanyInfo(BaseModel):
    """Represents company/person information (Rechnungssteller/Empfänger)"""
    name: str = Field(..., description="Company or person name")
    address: Optional[str] = Field(None, description="Street address")
    postal_code: Optional[str] = Field(None, description="Postal code")
    city: Optional[str] = Field(None, description="City")
    country: Optional[str] = Field(None, description="Country")
    email: Optional[str] = Field(None, description="Email address")
    phone: Optional[str] = Field(None, description="Phone number")
    tax_id: Optional[str] = Field(None, description="Tax ID / USt-ID")
    
    class Config:
        extra = "allow"


class LineItem(BaseModel):
    """Represents a single line item (Position) on the invoice"""
    position_number: Optional[int] = Field(None, description="Line item number")
    description: str = Field(..., description="Item description (Beschreibung)")
    quantity: float = Field(..., description="Quantity (Menge)")
    unit: Optional[str] = Field(None, description="Unit of measurement")
    unit_price: float = Field(..., description="Unit price (Einheitspreis)")
    total_price: float = Field(..., description="Total price for this line (Gesamtpreis)")
    
    class Config:
        extra = "allow"


class InvoiceData(BaseModel):
    """
    Complete German invoice data model based on DIN 5008 standard.
    All optional fields can be null if not recognized.
    """
    # === Basic Information ===
    invoice_number: str = Field(..., description="Invoice number (Rechnungsnummer)")
    invoice_date: str = Field(..., description="Invoice date (Rechnungsdatum) - ISO format")
    due_date: Optional[str] = Field(None, description="Due date (Fälligkeitsdatum) - ISO format")
    service_date: Optional[str] = Field(None, description="Service date (Leistungsdatum) - ISO format")
    
    # === Parties ===
    issuer: CompanyInfo = Field(..., description="Issuer/Vendor (Rechnungssteller)")
    customer: CompanyInfo = Field(..., description="Customer/Recipient (Rechnungsempfänger)")
    
    # === Line Items ===
    line_items: List[LineItem] = Field(default_factory=list, description="Line items (Positionen)")
    
    # === Amounts ===
    subtotal_net: Optional[float] = Field(None, description="Subtotal net (Gesamtbetrag netto)")
    tax_amount: Optional[float] = Field(None, description="Tax amount (Umsatzsteuer)")
    tax_rate: Optional[float] = Field(None, description="Tax rate in % (Steuersatz)")
    total_gross: Optional[float] = Field(None, description="Total gross (Gesamtbetrag brutto)")
    
    # === Bank Information ===
    iban: Optional[str] = Field(None, description="IBAN account number")
    bic: Optional[str] = Field(None, description="SWIFT/BIC code")
    
    # === Additional Information ===
    order_number: Optional[str] = Field(None, description="Order number (Bestellnummer)")
    delivery_note_number: Optional[str] = Field(None, description="Delivery note (Lieferscheinnummer)")
    payment_terms: Optional[str] = Field(None, description="Payment terms (Zahlungsbedingungen)")
    notes: Optional[str] = Field(None, description="Notes/Remarks (Notizen)")
    currency: Optional[str] = Field(default="EUR", description="Currency code (default: EUR)")
    
    class Config:
        extra = "allow"
        json_schema_extra = {
            "example": {
                "invoice_number": "INV-2024-001234",
                "invoice_date": "2024-04-28",
                "due_date": "2024-05-28",
                "issuer": {
                    "name": "Example GmbH",
                    "address": "Musterstrasse 1",
                    "postal_code": "10115",
                    "city": "Berlin",
                    "country": "Germany",
                    "tax_id": "DE123456789"
                },
                "customer": {
                    "name": "Kundenname AG",
                    "address": "Kundenstrasse 2",
                    "postal_code": "80331",
                    "city": "München",
                    "country": "Germany"
                },
                "line_items": [
                    {
                        "description": "Beratung",
                        "quantity": 10,
                        "unit": "h",
                        "unit_price": 100.00,
                        "total_price": 1000.00
                    }
                ],
                "subtotal_net": 1000.00,
                "tax_amount": 190.00,
                "tax_rate": 19.0,
                "total_gross": 1190.00
            }
        }


# ============================================================================
# OCR Engine Models
# ============================================================================

class OCRResult(BaseModel):
    """Raw output from OCR processing"""
    raw_text: str = Field(..., description="Raw extracted text from OCR")
    confidence: Optional[float] = Field(None, description="Average confidence score (0-1)")
    page_count: int = Field(1, description="Number of pages processed")
    processing_time_ms: float = Field(..., description="Time taken for OCR in milliseconds")
    text_blocks: List["OCRTextBlock"] = Field(default_factory=list, description="OCR text blocks with coordinates")
    
    class Config:
        extra = "allow"


class OCRTextBlock(BaseModel):
    """A single OCR text block with geometry."""
    page_index: int = Field(1, description="Page index starting from 1")
    text: str = Field(..., description="Recognized text")
    confidence: Optional[float] = Field(None, description="Confidence for this text block")
    bbox: List[List[float]] = Field(default_factory=list, description="Polygon coordinates for the text block")

    class Config:
        extra = "allow"


class FieldConfidence(BaseModel):
    """Field-level confidence and explanation."""
    field: str = Field(..., description="Field name")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score from 0 to 1")
    label: str = Field(..., description="Human-readable label such as green/yellow/red")
    reason: Optional[str] = Field(None, description="Short explanation for the score")
    evidence_text: Optional[str] = Field(None, description="OCR text used as evidence")
    status: Optional[str] = Field(None, description="Status such as confirmed/review/critical")
    is_missing: bool = Field(False, description="Whether this field is missing (excluded from LLM score average)")

    class Config:
        extra = "allow"


class ExtractionInsight(BaseModel):
    """LLM explainability and validation metadata."""
    summary: Optional[str] = Field(None, description="Short explanation for the overall confidence")
    reasoning_steps: List[str] = Field(default_factory=list, description="Short reasoning or validation steps")
    validation_notes: List[str] = Field(default_factory=list, description="Validation notes or warnings")
    field_confidences: List[FieldConfidence] = Field(default_factory=list, description="Per-field confidence details")

    class Config:
        extra = "allow"


# ============================================================================
# Extraction Job Models
# ============================================================================

class ExtractionRequest(BaseModel):
    """Request model for invoice extraction"""
    file_path: Optional[str] = Field(None, description="Path to file (if pre-uploaded)")
    user_id: Optional[str] = Field(None, description="Optional user ID for tracking")
    batch_id: Optional[str] = Field(None, description="Optional batch processing ID")


class ExtractionResponse(BaseModel):
    """Standard response for invoice extraction"""
    extraction_id: str = Field(..., description="Unique extraction ID")
    status: str = Field(..., description="Status: pending, processing, success, failed")
    invoice_data: Optional[InvoiceData] = Field(None, description="Extracted invoice data")
    ocr_result: Optional[OCRResult] = Field(None, description="OCR processing details")
    analysis: Optional[ExtractionInsight] = Field(None, description="Explainability and field confidence metadata")
    errors: List[str] = Field(default_factory=list, description="Error messages if any")
    confidence_score: Optional[float] = Field(None, description="Overall extraction confidence")
    ocr_confidence_score: Optional[float] = Field(None, description="OCR confidence score (0-1)")
    llm_confidence_score: Optional[float] = Field(None, description="LLM confidence score (0-1)")
    pipeline_confidence_score: Optional[float] = Field(None, description="End-to-end pipeline confidence score (0-1)")
    created_at: datetime = Field(default_factory=datetime.utcnow, description="Creation timestamp")
    updated_at: datetime = Field(default_factory=datetime.utcnow, description="Last update timestamp")
    processing_time_ms: float = Field(0, description="Total processing time")
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class HealthCheckResponse(BaseModel):
    """Health check response"""
    status: str = Field(..., description="Status: ok, degraded, error")
    ocr_available: bool = Field(..., description="OCR module ready")
    llm_available: bool = Field(..., description="LLM service ready")
    database_available: bool = Field(..., description="Database connection ready")
    timestamp: datetime = Field(default_factory=datetime.utcnow, description="Check timestamp")


class ErrorResponse(BaseModel):
    """Standard error response"""
    error: str = Field(..., description="Error message")
    error_code: str = Field(..., description="Error code for tracking")
    details: Optional[Dict[str, Any]] = Field(None, description="Additional details")
    timestamp: datetime = Field(default_factory=datetime.utcnow, description="Error timestamp")


# ============================================================================
# Validation helpers
# ============================================================================

def validate_german_date_format(date_str: str) -> bool:
    """Validate German date format (DD.MM.YYYY or ISO YYYY-MM-DD)"""
    from datetime import datetime
    for fmt in ["%d.%m.%Y", "%Y-%m-%d", "%d/%m/%Y"]:
        try:
            datetime.strptime(date_str, fmt)
            return True
        except ValueError:
            continue
    return False


def validate_german_currency(amount_str: str) -> Optional[float]:
    """
    Parse German currency format.
    Accepts: 1.234,56 (German) or 1,234.56 (English)
    Returns: float value or None if invalid
    """
    if not amount_str:
        return None
    
    # Remove whitespace and common currency symbols
    amount_str = amount_str.strip().replace("€", "").replace("EUR", "").strip()
    
    # Try German format (1.234,56)
    if "," in amount_str:
        amount_str = amount_str.replace(".", "").replace(",", ".")
    
    try:
        return float(amount_str)
    except ValueError:
        return None
    


# ============================================================================
# SQLAlchemy Models (for database)
# ============================================================================

from sqlalchemy import Column, String, DateTime, Float, Text, Integer
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.dialects.postgresql import JSON

Base = declarative_base()


class InvoiceRecord(Base):
    """SQLAlchemy model for invoice records in database"""
    __tablename__ = "invoices"
    
    id = Column(String(36), primary_key=True)
    file_name = Column(String(255), nullable=False)
    ocr_text = Column(Text, nullable=True)
    extracted_data = Column(JSON, nullable=True)  # Stores InvoiceData as JSON
    extraction_status = Column(String(20), default="pending")  # pending, success, failed
    confidence_score = Column(Float, nullable=True)
    processing_time_ms = Column(Float, default=0)
    error_message = Column(Text, nullable=True)
    user_id = Column(String(100), nullable=True)
    batch_id = Column(String(100), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    def __repr__(self):
        return f"<InvoiceRecord(id={self.id}, file={self.file_name}, status={self.extraction_status})>"


OCRResult.model_rebuild()

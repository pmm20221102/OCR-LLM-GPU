"""
LLM Engine module for structured invoice field extraction using Ollama and Mistral.
Handles communication with local Ollama service and JSON parsing.
"""

import json
import logging
import asyncio
import os
from typing import Optional, Dict, Any, List
from datetime import datetime
import re
from pathlib import Path

import requests
from pydantic import ValidationError

from backend.models import (
    InvoiceData,
    CompanyInfo,
    LineItem,
    ExtractionInsight,
    FieldConfidence,
    validate_german_currency,
)


logger = logging.getLogger(__name__)


class OllamaClient:
    """
    Client for communicating with Ollama service.
    Extracts structured invoice data from OCR text using Mistral LLM.
    """
    
    def __init__(self, host: str = "http://localhost:11434", 
                 model: str = "mistral",
                 temperature: float = 0.0,
                 top_p: float = 0.9,
                 max_tokens: int = 1000,
                 prompt_path: Optional[str] = None,
                 seed: int = 42):
        """
        Initialize Ollama client.
        """
        self.host = host
        self.model = model
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.prompt_path = prompt_path or os.getenv("LLM_PROMPT_FILE")
        self.seed = seed
        self._available = False
        
        logger.info(f"Initializing Ollama client: {host}, model: {model}")
        self._check_availability()
    
    def _check_availability(self) -> bool:
        """Check if Ollama service is available."""
        try:
            response = requests.get(f"{self.host}/api/tags", timeout=5)
            if response.status_code == 200:
                self._available = True
                logger.info("Ollama service is available")
                return True
        except Exception as e:
            logger.warning(f"Ollama service not available: {e}")
        
        self._available = False
        return False
    
    @property
    def is_available(self) -> bool:
        """Check if LLM service is available."""
        return self._available
    
    def _get_extraction_prompt(self) -> str:
        """Get the system prompt for invoice field extraction."""
        return self._load_extraction_prompt()

    def _default_extraction_prompt(self) -> str:
        return """Du bist ein Experte für die Verarbeitung von Rechnungen in deutscher Sprache.
    Deine Aufgabe ist es, aus dem bereitgestellten Rechnungstext strukturierte Daten zu extrahieren.

    WICHTIG ZU TABELLEN UND LISTEN:
    - Wenn der OCR-Text Tabellenzeilen bereits linearisiert hat, nutze nur die tatsächlich sichtbaren Zeilen.
    - Erfinde keine Spalten, keine Positionen und keine Beträge.
    - Wenn es eine Positionsliste oder Tabelle gibt, mappe jede erkennbare Zeile auf ein line_items-Element.
    - Wenn eine Zeile unvollständig ist, setze nicht vorhandene Werte auf null statt zu raten.

    EXTRA-AUFGABE (AUDIT-FREUNDLICH):
    - Gib zusätzlich zu den extrahierten Feldern eine ausführliche `analysis` zurück. Diese muss folgende Schlüssel enthalten:
      - `summary`: Ein zusammenhängender, audit-orientierter Absatz (3-6 Sätze), der begründet, warum die Extraktion vertrauenswürdig ist oder welche Felder geprüft werden müssen.
      - `reasoning_steps`: Eine Liste mit 4-8 kurzen Prüfschritten oder Beobachtungen (z. B. "Bruttobetrag stimmt mit Netto+Steuer überein").
      - `validation_notes`: Liste von Warnungen oder Inkonsistenzen (z. B. "Steuersatz fehlt" oder "Beträge weichen um X ab").
      - `field_confidences`: Für jedes relevante Feld ein Objekt mit `field`, `confidence` (0.0-1.0), `label` (confirmed/review/critical), `reason`, `evidence_text` und `is_missing`.
      - `recommendations`: Kurze, praktische Handlungsempfehlungen für die Buchhaltung (z. B. "Prüfe IBAN manuell").
      - `audit_trail`: Metadaten mit `model`, `temperature`, `seed`, `prompt_id` (falls vorhanden) und `timestamp`.

    EXTRAHIERTE FELDER (ERFORDERLICH):
    - invoice_number, invoice_date, issuer, customer, line_items, total_gross

    OPTIONALE FELDER: due_date, service_date, subtotal_net, tax_amount, tax_rate, iban, bic, order_number, delivery_note_number, payment_terms, notes, currency

    ANWEISUNGEN:
    1. Gib AUSSCHLIESSLICH ein gültiges JSON-Objekt zurück, ohne zusätzlichen erläuternden Text.
    2. Für jedes Feld: setze auf null, wenn nicht gefunden; liefere `field_confidences` mit plausibler Begründung.
    3. Normalisiere Zahlen/Datum, konvertiere deutsche Zahlenformate (1.234,56 → 1234.56) und Datumsformate (DD.MM.YYYY → YYYY-MM-DD).
    4. Benutze im `evidence_text` kurze Ausschnitte aus dem OCR-Text (max. 120 Zeichen), die die Extraktion stützen.
    5. Wenn Unsicherheit besteht, erkläre in `reason` kurz, welche Heuristik angewendet wurde.

    RECHNUNGSTEXT:
    """
 

    def _load_extraction_prompt(self) -> str:
        """Load the extraction prompt from disk when configured, otherwise use the built-in default."""
        if self.prompt_path:
            prompt_file = Path(self.prompt_path)
            if prompt_file.exists():
                try:
                    return prompt_file.read_text(encoding="utf-8")
                except Exception as exc:
                    logger.warning("Failed to read prompt file %s: %s", prompt_file, exc)

        default_prompt_file = Path(__file__).resolve().parents[1] / "prompts" / "invoice_extraction_prompt.txt"
        if default_prompt_file.exists():
            try:
                return default_prompt_file.read_text(encoding="utf-8")
            except Exception as exc:
                logger.warning("Failed to read default prompt file %s: %s", default_prompt_file, exc)

        return self._default_extraction_prompt()

    def _confidence_level(self, confidence: float) -> str:
        if confidence >= 0.85:
            return "green"
        if confidence >= 0.65:
            return "yellow"
        return "red"

    def _confidence_status(self, confidence: float) -> str:
        if confidence >= 0.85:
            return "confirmed"
        if confidence >= 0.65:
            return "review"
        return "critical"

    def _normalize_text(self, value: Optional[str]) -> str:
        if value is None:
            return ""
        return re.sub(r"\s+", "", str(value)).lower().replace("€", "")

    def _find_evidence_text(self, ocr_text: str, value: Optional[str]) -> Optional[str]:
        if not value:
            return None
        value_text = str(value).strip()
        if not value_text:
            return None

        normalized_text = self._normalize_text(ocr_text)
        candidates = [value_text]

        try:
            numeric_value = float(str(value_text).replace("%", "").replace("€", "").replace(",", "."))
            candidates.extend([
                f"{numeric_value:.2f}",
                f"{numeric_value:.0f}",
                f"{numeric_value:.2f}".replace(".", ","),
            ])
        except Exception:
            pass

        for candidate in candidates:
            normalized_candidate = self._normalize_text(candidate)
            if normalized_candidate and normalized_candidate in normalized_text:
                return candidate

        return None

    def _make_field_confidence(
        self,
        field: str,
        confidence: float,
        reason: str,
        evidence_text: Optional[str] = None,
        is_missing: bool = False,
    ) -> FieldConfidence:
        score = max(0.0, min(float(confidence), 1.0))
        return FieldConfidence(
            field=field,
            confidence=score,
            label=self._confidence_level(score),
            reason=reason,
            evidence_text=evidence_text,
            status=self._confidence_status(score),
            is_missing=is_missing,
        )

    def _build_default_analysis(
        self,
        extracted_data: Dict[str, Any],
        ocr_text: str,
        validation_notes: Optional[List[str]] = None,
        llm_summary: Optional[str] = None,
        llm_reasoning_steps: Optional[List[str]] = None,
        llm_field_confidences: Optional[List[FieldConfidence]] = None,
    ) -> ExtractionInsight:
        """Create a human-readable trust explanation even when the LLM omits it."""

        validation_notes = [note for note in (validation_notes or []) if note]
        field_confidences: Dict[str, FieldConfidence] = {}

        def add_confidence(
            field: str,
            score: float,
            reason: str,
            evidence: Optional[str] = None,
            is_missing: bool = False,
        ) -> None:
            field_confidences[field] = self._make_field_confidence(field, score, reason, evidence, is_missing=is_missing)

        invoice_number = extracted_data.get("invoice_number")
        invoice_date = extracted_data.get("invoice_date")
        due_date = extracted_data.get("due_date")
        service_date = extracted_data.get("service_date")
        subtotal_net = extracted_data.get("subtotal_net")
        tax_amount = extracted_data.get("tax_amount")
        tax_rate = extracted_data.get("tax_rate")
        total_gross = extracted_data.get("total_gross")
        iban = extracted_data.get("iban")
        bic = extracted_data.get("bic")

        issuer = extracted_data.get("issuer") or {}
        customer = extracted_data.get("customer") or {}
        issuer_name = issuer.get("name") if isinstance(issuer, dict) else None
        customer_name = customer.get("name") if isinstance(customer, dict) else None

        add_confidence(
            "invoice_number",
            0.95 if self._find_evidence_text(ocr_text, invoice_number) else (0.72 if invoice_number else 0.2),
            "Rechnungsnummer wurde im OCR-Text eindeutig gefunden." if self._find_evidence_text(ocr_text, invoice_number) else "Rechnungsnummer ist nur teilweise abgesichert." if invoice_number else "Rechnungsnummer fehlt.",
            self._find_evidence_text(ocr_text, invoice_number),
            is_missing=not bool(invoice_number),
        )
        add_confidence(
            "invoice_date",
            0.93 if self._find_evidence_text(ocr_text, invoice_date) else (0.7 if invoice_date else 0.2),
            "Datum ist klar lesbar." if self._find_evidence_text(ocr_text, invoice_date) else "Datum wurde plausibel interpretiert." if invoice_date else "Datum fehlt.",
            self._find_evidence_text(ocr_text, invoice_date),
            is_missing=not bool(invoice_date),
        )
        add_confidence(
            "due_date",
            0.82 if self._find_evidence_text(ocr_text, due_date) else (0.6 if due_date else 0.2),
            "Fälligkeitsdatum wurde im Beleg erkannt." if self._find_evidence_text(ocr_text, due_date) else "Fälligkeitsdatum ist eher heuristisch abgeleitet." if due_date else "Fälligkeitsdatum fehlt.",
            self._find_evidence_text(ocr_text, due_date),
            is_missing=not bool(due_date),
        )
        add_confidence(
            "service_date",
            0.82 if self._find_evidence_text(ocr_text, service_date) else (0.6 if service_date else 0.2),
            "Leistungsdatum wurde im Text gefunden." if self._find_evidence_text(ocr_text, service_date) else "Leistungsdatum ist nur indirekt belegt." if service_date else "Leistungsdatum fehlt.",
            self._find_evidence_text(ocr_text, service_date),
            is_missing=not bool(service_date),
        )

        total_hint = f"{float(total_gross):.2f}" if isinstance(total_gross, (int, float)) else total_gross
        net_hint = f"{float(subtotal_net):.2f}" if isinstance(subtotal_net, (int, float)) else subtotal_net
        tax_hint = f"{float(tax_amount):.2f}" if isinstance(tax_amount, (int, float)) else tax_amount

        if isinstance(subtotal_net, (int, float)) and isinstance(tax_amount, (int, float)) and isinstance(total_gross, (int, float)):
            expected_total = float(subtotal_net) + float(tax_amount)
            delta = abs(expected_total - float(total_gross))
            if delta <= 0.05:
                amount_score = 0.96
                amount_reason = f"Beträge sind konsistent: {expected_total:.2f} = {float(total_gross):.2f}."
            else:
                amount_score = 0.58
                amount_reason = f"Beträge weichen ab: {expected_total:.2f} statt {float(total_gross):.2f}."
                validation_notes.append(amount_reason)
        else:
            amount_score = 0.67 if total_gross is not None else 0.2
            amount_reason = "Beträge wurden erkannt, aber nicht vollständig gegengeprüft." if total_gross is not None else "Bruttobetrag fehlt."

        add_confidence("subtotal_net", 0.9 if self._find_evidence_text(ocr_text, net_hint) else amount_score, "Nettobetrag wurde aus dem Rechnungsblock abgeleitet.", self._find_evidence_text(ocr_text, net_hint), is_missing=subtotal_net is None)
        add_confidence("tax_amount", 0.9 if self._find_evidence_text(ocr_text, tax_hint) else amount_score, "Umsatzsteuer wurde aus dem Rechnungsblock abgeleitet.", self._find_evidence_text(ocr_text, tax_hint), is_missing=tax_amount is None)
        add_confidence("tax_rate", 0.88 if tax_rate is not None else 0.2, "Steuersatz ist plausibel vorhanden." if tax_rate is not None else "Steuersatz fehlt.", self._find_evidence_text(ocr_text, tax_rate), is_missing=tax_rate is None)
        add_confidence("total_gross", amount_score, amount_reason, self._find_evidence_text(ocr_text, total_hint), is_missing=total_gross is None)
        add_confidence("iban", 0.95 if self._find_evidence_text(ocr_text, iban) else (0.72 if iban else 0.2), "IBAN wurde im OCR-Text gefunden." if self._find_evidence_text(ocr_text, iban) else "IBAN ist nur teilweise abgesichert." if iban else "IBAN fehlt.", self._find_evidence_text(ocr_text, iban), is_missing=not bool(iban))
        add_confidence("bic", 0.9 if self._find_evidence_text(ocr_text, bic) else (0.6 if bic else 0.2), "BIC/SWIFT wurde gefunden." if self._find_evidence_text(ocr_text, bic) else "BIC/SWIFT ist nur schwach abgesichert." if bic else "BIC fehlt.", self._find_evidence_text(ocr_text, bic), is_missing=not bool(bic))
        add_confidence("issuer.name", 0.92 if self._find_evidence_text(ocr_text, issuer_name) else (0.7 if issuer_name else 0.2), "Rechnungssteller wurde erkannt." if self._find_evidence_text(ocr_text, issuer_name) else "Rechnungssteller ist plausibel, aber nicht im OCR-Text bestätigt." if issuer_name else "Rechnungssteller fehlt.", self._find_evidence_text(ocr_text, issuer_name), is_missing=not bool(issuer_name))
        add_confidence("customer.name", 0.9 if self._find_evidence_text(ocr_text, customer_name) else (0.68 if customer_name else 0.2), "Rechnungsempfänger wurde erkannt." if self._find_evidence_text(ocr_text, customer_name) else "Rechnungsempfänger ist plausibel, aber nicht direkt bestätigt." if customer_name else "Rechnungsempfänger fehlt.", self._find_evidence_text(ocr_text, customer_name), is_missing=not bool(customer_name))

        reasoning_steps = list(llm_reasoning_steps or [])
        if issuer_name:
            reasoning_steps.append(f"✅ Erkennbarer Rechnungssteller: {issuer_name}")
        if invoice_number:
            reasoning_steps.append(f"✅ Rechnungsnummer extrahiert: {invoice_number}")
        if total_gross is not None:
            reasoning_steps.append(f"✅ Bruttobetrag erkannt: {total_gross}")
        if isinstance(subtotal_net, (int, float)) and isinstance(tax_amount, (int, float)) and isinstance(total_gross, (int, float)):
            expected_total = float(subtotal_net) + float(tax_amount)
            if abs(expected_total - float(total_gross)) <= 0.05:
                reasoning_steps.append(f"✅ Plausibilitätscheck: {float(subtotal_net):.2f} + {float(tax_amount):.2f} = {float(total_gross):.2f}")
            else:
                reasoning_steps.append(f"⚠️ Plausibilitätscheck: {float(subtotal_net):.2f} + {float(tax_amount):.2f} ≠ {float(total_gross):.2f}")
        if validation_notes:
            reasoning_steps.extend([f"⚠️ {note}" for note in validation_notes if note])

        summary = llm_summary or (
            "Die Extraktion wirkt insgesamt plausibel und wurde gegen OCR-Text sowie Rechenregeln geprüft."
            if amount_score >= 0.85 else
            "Mehrere Schlüsselfelder wurden erkannt, aber einige Beträge oder Bezüge sollten manuell geprüft werden."
        )

        combined_field_confidences = list(field_confidences.values())
        if llm_field_confidences:
            by_field = {item.field: item for item in combined_field_confidences}
            for item in llm_field_confidences:
                existing = by_field.get(item.field)
                if existing is None:
                    by_field[item.field] = item
                else:
                    existing.confidence = max(existing.confidence, item.confidence)
                    existing.reason = existing.reason or item.reason
                    existing.evidence_text = existing.evidence_text or item.evidence_text
                    existing.label = existing.label or item.label
                    existing.status = existing.status or item.status
            combined_field_confidences = list(by_field.values())

        combined_field_confidences.sort(key=lambda item: item.confidence, reverse=True)

        # Build an expanded, auditor-focused summary when LLM did not provide one.
        explanation_parts = []

        # Top confirmations
        high = [c for c in combined_field_confidences if c.confidence >= 0.85 and not c.is_missing]
        mid = [c for c in combined_field_confidences if 0.65 <= c.confidence < 0.85 and not c.is_missing]
        low = [c for c in combined_field_confidences if c.confidence < 0.65 and not c.is_missing]
        missing = [c for c in combined_field_confidences if c.is_missing]

        if high:
            names = ', '.join([c.field for c in high[:5]])
            explanation_parts.append(f"Hohe Zuverlässigkeit für {names} (klarer OCR-Beleg oder konsistente Betragslogik).")
        if mid:
            names = ', '.join([c.field for c in mid[:5]])
            explanation_parts.append(f"Mittlere Zuverlässigkeit für {names} (teilweise heuristisch ergänzt).")
        if low:
            names = ', '.join([c.field for c in low[:5]])
            explanation_parts.append(f"Niedrige Zuverlässigkeit für {names} — manuelle Prüfung empfohlen.")
        if missing:
            names = ', '.join([c.field for c in missing[:5]])
            explanation_parts.append(f"Nicht gefunden: {names} (Werte wurden als null gesetzt).")

        # Add top validation notes
        if validation_notes:
            top_notes = '; '.join(validation_notes[:3])
            explanation_parts.append(f"Gefundene Inkonsistenzen: {top_notes}.")

        # Recommendations
        recs = []
        if low:
            recs.append("Prüfe die aufgeführten Felder manuell und vergleiche mit dem PDF.")
        if missing:
            recs.append("Fehlende Pflichtfelder müssen vor Verbuchung ergänzt werden.")
        if not recs:
            recs.append("Keine sofortigen Maßnahmen erforderlich; stichprobenartige Prüfung empfohlen.")

        audit_trail = {
            "model": getattr(self, 'model', 'unknown'),
            "temperature": getattr(self, 'temperature', None),
            "seed": getattr(self, 'seed', None),
            "timestamp": datetime.utcnow().isoformat() + "Z"
        }

        detailed_summary = (llm_summary or '') + ' ' + ' '.join(explanation_parts)
        detailed_summary = (detailed_summary.strip() + '\nEmpfehlungen: ' + ' '.join(recs)).strip()

        # Append audit trail to the end of the summary for transparency
        detailed_summary += f"\nAudit-Trail: model={audit_trail['model']}, temp={audit_trail['temperature']}, seed={audit_trail['seed']}, ts={audit_trail['timestamp']}"

        return ExtractionInsight(
            summary=detailed_summary,
            reasoning_steps=reasoning_steps[:12],
            validation_notes=validation_notes[:12],
            field_confidences=combined_field_confidences,
        )

    def _normalize_field_confidences(self, field_confidences: Any) -> List[FieldConfidence]:
        normalized: List[FieldConfidence] = []
        if not field_confidences:
            return normalized

        if isinstance(field_confidences, dict):
            iterable = [
                {"field": key, **(value if isinstance(value, dict) else {"confidence": value})}
                for key, value in field_confidences.items()
            ]
        else:
            iterable = field_confidences

        for item in iterable:
            if isinstance(item, FieldConfidence):
                normalized.append(item)
                continue
            if isinstance(item, dict):
                confidence = float(item.get("confidence", 0.0) or 0.0)
                normalized.append(FieldConfidence(
                    field=str(item.get("field", "unknown")),
                    confidence=max(0.0, min(confidence, 1.0)),
                    label=str(item.get("label") or self._confidence_level(confidence)),
                    reason=item.get("reason"),
                    evidence_text=item.get("evidence_text") or item.get("evidence"),
                    status=item.get("status") or self._confidence_status(confidence),
                    is_missing=bool(item.get("is_missing", False)),
                ))
        return normalized
    
    def _parse_json_response(self, response_text: str) -> Dict[str, Any]:
        """
        Parse JSON from LLM response, handling various formats.
        """
        # Try direct JSON parsing first
        try:
            return json.loads(response_text)
        except json.JSONDecodeError:
            pass
        
        # Try to extract JSON from markdown code blocks first.
        # Prefer the content of a fenced JSON block, then fall back to a
        # balanced-brace scan that can handle nested objects.
        code_block_match = re.search(r'```(?:json)?\s*(.*?)\s*```', response_text, re.DOTALL | re.IGNORECASE)
        if code_block_match:
            block_text = code_block_match.group(1).strip()
            try:
                return json.loads(block_text)
            except json.JSONDecodeError:
                balanced = self._extract_balanced_json_object(block_text)
                if balanced:
                    try:
                        return json.loads(balanced)
                    except json.JSONDecodeError:
                        pass

        # Try to extract the first balanced JSON object from the whole response.
        balanced_json = self._extract_balanced_json_object(response_text)
        if balanced_json:
            try:
                return json.loads(balanced_json)
            except json.JSONDecodeError:
                pass
        
        raise ValueError(f"Could not parse JSON from response: {response_text[:200]}")

    def _extract_balanced_json_object(self, text: str) -> Optional[str]:
        """Extract the first balanced JSON object from arbitrary text.

        This is intentionally conservative: it returns the first top-level
        object delimited by braces while respecting string literals and escape
        sequences.
        """
        start = text.find("{")
        if start == -1:
            return None

        depth = 0
        in_string = False
        escape = False

        for index in range(start, len(text)):
            char = text[index]

            if in_string:
                if escape:
                    escape = False
                elif char == "\\":
                    escape = True
                elif char == '"':
                    in_string = False
                continue

            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return text[start:index + 1]

        return None
    
    def _normalize_invoice_data(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Normalize extracted data to match InvoiceData schema.
        """
        # Parse issuer
        issuer_data = data.get("issuer", {})
        if isinstance(issuer_data, str):
            issuer_data = {"name": issuer_data}
        data["issuer"] = {
            "name": issuer_data.get("name", "Unknown"),
            "address": issuer_data.get("address"),
            "postal_code": issuer_data.get("postal_code"),
            "city": issuer_data.get("city"),
            "country": issuer_data.get("country", "Germany"),
            "tax_id": issuer_data.get("tax_id"),
            "email": issuer_data.get("email"),
            "phone": issuer_data.get("phone"),
        }
        
        # Parse customer
        customer_data = data.get("customer", {})
        if isinstance(customer_data, str):
            customer_data = {"name": customer_data}
        data["customer"] = {
            "name": customer_data.get("name", "Unknown"),
            "address": customer_data.get("address"),
            "postal_code": customer_data.get("postal_code"),
            "city": customer_data.get("city"),
            "country": customer_data.get("country", "Germany"),
            "tax_id": customer_data.get("tax_id"),
            "email": customer_data.get("email"),
            "phone": customer_data.get("phone"),
        }
        
        # Parse line items
        line_items = data.get("line_items", [])
        normalized_items = []
        if line_items:
            for item in line_items:
                if isinstance(item, dict):
                    normalized_items.append({
                        "position_number": item.get("position_number"),
                        "description": item.get("description", ""),
                        "quantity": float(item.get("quantity", 0)) if item.get("quantity") else 0,
                        "unit": item.get("unit"),
                        "unit_price": float(item.get("unit_price", 0)) if item.get("unit_price") else 0,
                        "total_price": float(item.get("total_price", 0)) if item.get("total_price") else 0,
                    })
        data["line_items"] = normalized_items
        
        # Normalize numeric fields (German format → float)
        for field in ["subtotal_net", "tax_amount", "total_gross"]:
            if field in data and data[field]:
                value = validate_german_currency(str(data[field]))
                if value is not None:
                    data[field] = value
        
        # Parse tax_rate as float if it's a string
        if "tax_rate" in data and isinstance(data["tax_rate"], str):
            try:
                data["tax_rate"] = float(data["tax_rate"].replace("%", "").strip())
            except (ValueError, AttributeError):
                pass
        
        # Ensure currency is set
        if "currency" not in data or not data["currency"]:
            data["currency"] = "EUR"
        
        return data
    
    def extract_fields(self, ocr_text: str) -> tuple[Optional[InvoiceData], Optional[ExtractionInsight], List[str]]:
        """
        Extract invoice fields from OCR text using LLM.
        """
        if not self.is_available:
            return None, None, ["Ollama service not available"]
        
        errors = []
        
        try:
            logger.info("Starting LLM extraction")
            start_time = datetime.utcnow()
            
            # Prepare prompt
            system_prompt = self._get_extraction_prompt()
            user_prompt = f"{system_prompt}{ocr_text}"
            
            # Call Ollama API
            response = requests.post(
                f"{self.host}/api/generate",
                json={
                    "model": self.model,
                    "prompt": user_prompt,
                    "stream": False,
                    "format": "json",
                    "options": {
                        "temperature": self.temperature,
                        "top_p": self.top_p,
                        "seed": self.seed,
                        "num_predict": self.max_tokens,
                    },
                },
                timeout=120
            )
            
            if response.status_code != 200:
                error_msg = f"Ollama API error: {response.status_code}"
                logger.error(error_msg)
                errors.append(error_msg)
                return None, None, errors
            
            response_data = response.json()
            llm_response = response_data.get("response", "")
            
            processing_time = (datetime.utcnow() - start_time).total_seconds()
            logger.info(f"LLM extraction completed in {processing_time:.2f}s")
            
            # Parse JSON from response
            try:
                extracted_data = self._parse_json_response(llm_response)
            except ValueError as e:
                error_msg = f"JSON parsing failed: {str(e)}"
                logger.error(error_msg)
                errors.append(error_msg)
                logger.debug(f"LLM response: {llm_response[:500]}")
                return None, None, errors

            raw_analysis = extracted_data.pop("analysis", None) or {}
            llm_summary = None
            llm_reasoning_steps: List[str] = []
            llm_validation_notes: List[str] = []
            llm_field_confidences: List[FieldConfidence] = []

            if isinstance(raw_analysis, dict):
                llm_summary = raw_analysis.get("summary") or raw_analysis.get("explanation")
                llm_reasoning_steps = [step for step in raw_analysis.get("reasoning_steps", []) if step]
                llm_validation_notes = [note for note in raw_analysis.get("validation_notes", []) if note]
                llm_field_confidences = self._normalize_field_confidences(raw_analysis.get("field_confidences", []))
            
            # Normalize data
            extracted_data = self._normalize_invoice_data(extracted_data)

            analysis = self._build_default_analysis(
                extracted_data=extracted_data,
                ocr_text=ocr_text,
                validation_notes=llm_validation_notes,
                llm_summary=llm_summary,
                llm_reasoning_steps=llm_reasoning_steps,
                llm_field_confidences=llm_field_confidences,
            )
            
            # Validate with Pydantic
            try:
                invoice_data = InvoiceData(**extracted_data)
                logger.info("Invoice data successfully validated")
                return invoice_data, analysis, errors
            except ValidationError as e:
                error_msg = f"Validation error: {e.error_count()} field(s) invalid"
                logger.warning(error_msg)
                errors.append(error_msg)
                # Try with lenient defaults
                try:
                    extracted_data.setdefault("invoice_number", "UNKNOWN")
                    extracted_data.setdefault("invoice_date", "1900-01-01")
                    extracted_data.setdefault("issuer", {"name": "Unknown"})
                    extracted_data.setdefault("customer", {"name": "Unknown"})
                    invoice_data = InvoiceData(**extracted_data)
                    logger.info("Invoice data validated with defaults")
                    return invoice_data, analysis, errors
                except ValidationError as ve:
                    error_msg = f"Strict validation failed: {ve}"
                    logger.error(error_msg)
                    errors.append(error_msg)
                    return None, analysis, errors
            
        except requests.exceptions.Timeout:
            error_msg = "LLM request timeout (>120s)"
            logger.error(error_msg)
            errors.append(error_msg)
            return None, None, errors
        except Exception as e:
            error_msg = f"Unexpected error: {str(e)}"
            logger.error(error_msg, exc_info=True)
            errors.append(error_msg)
            return None, None, errors
    
    async def extract_fields_async(self, ocr_text: str) -> tuple[Optional[InvoiceData], Optional[ExtractionInsight], List[str]]:
        """
        Asynchronously extract invoice fields.
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.extract_fields, ocr_text)


# Global Ollama instance
_ollama_instance: Optional[OllamaClient] = None


def get_ollama_client(host: str = "http://localhost:11434",
                     model: str = "mistral",
                     temperature: float = 0.0,
                     top_p: float = 0.9,
                     max_tokens: int = 1000,
                     prompt_file: Optional[str] = None,
                     seed: int = 42) -> OllamaClient:
    """
    Get or create global Ollama client instance.
    """
    global _ollama_instance
    
    if _ollama_instance is None:
        _ollama_instance = OllamaClient(
            host=host,
            model=model,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            prompt_path=prompt_file,
            seed=seed,
        )
    
    return _ollama_instance

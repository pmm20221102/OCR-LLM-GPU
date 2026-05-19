"""
OCR Engine module for invoice text extraction using PaddleOCR.
Supports German language and handles PDF to image conversion.
"""

import os
import logging
import shutil
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
from datetime import datetime
import asyncio
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image
import cv2
import inspect
# Early suppress noisy logs from Paddle and PaddleOCR before imports
os.environ.setdefault('GLOG_minloglevel', '2')
os.environ.setdefault('PADDLEOCR_LOG_LEVEL', 'WARNING')
for _n in ('ppocr', 'paddle', 'paddleocr', 'paddlepaddle'):
    logging.getLogger(_n).setLevel(logging.WARNING)

try:
    from paddleocr import PaddleOCR
except ImportError:
    PaddleOCR = None

try:
    from pdf2image import convert_from_path
except ImportError:
    convert_from_path = None

from backend.models import OCRResult, OCRTextBlock


logger = logging.getLogger(__name__)


def _candidate_tesseract_paths() -> List[str]:
    """Return likely tesseract executable paths for the current machine."""
    candidates: List[str] = []

    for env_name in ("TESSERACT_CMD", "TESSERACT_PATH"):
        env_value = os.getenv(env_name)
        if env_value:
            candidates.append(env_value)

    which_path = shutil.which("tesseract")
    if which_path:
        candidates.append(which_path)

    windows_candidates = [
        r"C:\\Program Files\\Tesseract-OCR\\tesseract.exe",
        r"C:\\Program Files (x86)\\Tesseract-OCR\\tesseract.exe",
    ]

    local_appdata = os.getenv("LOCALAPPDATA")
    if local_appdata:
        windows_candidates.append(str(Path(local_appdata) / "Programs" / "Tesseract-OCR" / "tesseract.exe"))

    candidates.extend(windows_candidates)

    seen = set()
    ordered_candidates: List[str] = []
    for candidate in candidates:
        normalized = os.path.abspath(candidate)
        if normalized not in seen:
            seen.add(normalized)
            ordered_candidates.append(candidate)

    return ordered_candidates


def _configure_tesseract_cmd() -> Optional[str]:
    """Auto-detect the Tesseract executable and configure pytesseract if available."""
    try:
        import pytesseract
    except ImportError:
        return None

    current_cmd = getattr(pytesseract.pytesseract, "tesseract_cmd", "")
    if current_cmd and Path(current_cmd).exists():
        return current_cmd

    for candidate in _candidate_tesseract_paths():
        if Path(candidate).exists():
            pytesseract.pytesseract.tesseract_cmd = candidate
            logger.info("Configured pytesseract executable: %s", candidate)
            return candidate

    return None


class OCRProcessor:
    """
    OCR processor for extracting text from invoices.
    Supports both image and PDF inputs with German language support.
    """
    
    def __init__(self, languages: List[str] = None, use_gpu: bool = True, 
                 model_dir: Optional[str] = None):
        """
        Initialize OCR processor.
        
        Args:
            languages: List of language codes (default: ['de', 'en'])
            use_gpu: Whether to use GPU acceleration
            model_dir: Custom model directory path
        """
        # Suppress PaddleOCR DEBUG logs
        os.environ['PADDLEOCR_LOG_LEVEL'] = 'WARNING'
        logging.getLogger('paddleocr').setLevel(logging.WARNING)
        logging.getLogger('paddle').setLevel(logging.WARNING)
        logging.getLogger('paddlepaddle').setLevel(logging.WARNING)
        
        self.languages = languages or ['de', 'en']
        self.use_gpu = use_gpu
        self.model_dir = model_dir
        self.ocr = None
        self._initialized = False
        self._executor = ThreadPoolExecutor(max_workers=2)
        
        logger.info(f"Initializing OCR processor: languages={self.languages}, use_gpu={use_gpu}")
        
        try:
            if PaddleOCR is None:
                raise ImportError("PaddleOCR not installed. Install with: pip install paddleocr")
            
            # Initialize PaddleOCR. Build desired kwargs but filter them
            # against the actual PaddleOCR.__init__ signature to avoid
            # passing unsupported arguments (different versions have
            # different parameter names).
            # Pass a single language string as PaddleOCR expects (avoid
            # unhashable list passed into internal param handling).
            lang_value = self.languages[0] if isinstance(self.languages, (list, tuple)) and self.languages else self.languages
            desired_kwargs = {
                'lang': lang_value,
                'use_angle_cls': True,  # Detect document angle
                'use_gpu': self.use_gpu,
                'show_log': False,
            }

            if self.model_dir:
                # set environment var for model storage; some PaddleOCR
                # versions read PADDLEOCR_HOME
                os.environ['PADDLEOCR_HOME'] = self.model_dir
                # also provide explicit kw if supported later
                desired_kwargs['model_storage_directory'] = self.model_dir

            # Determine allowed init parameters
            try:
                params = inspect.signature(PaddleOCR.__init__).parameters
                # If the constructor accepts **kwargs, allow passing our desired
                # keys (some PaddleOCR versions rely on parse_args and accept
                # arbitrary kwargs via **kwargs).
                if 'kwargs' in params:
                    allowed = set(desired_kwargs.keys())
                else:
                    allowed = set(params.keys()) - {"self", "args", "kwargs"}
            except Exception:
                allowed = set(desired_kwargs.keys())

            # Filter kwargs to only supported ones
            init_kwargs = {k: v for k, v in desired_kwargs.items() if k in allowed}

            try:
                self.ocr = PaddleOCR(**init_kwargs)
                self._initialized = True
                logger.info("OCR processor initialized successfully (args=%s)", list(init_kwargs.keys()))
            except Exception as e:
                logger.warning(f"PaddleOCR init warning: {e}. Attempting fallback to 'en'.")
                # Attempt fallback to English
                desired_kwargs['lang'] = 'en'
                init_kwargs = {k: v for k, v in desired_kwargs.items() if k in allowed}
                try:
                    self.ocr = PaddleOCR(**init_kwargs)
                    self._initialized = True
                    logger.info("OCR processor initialized with fallback 'en' (args=%s)", list(init_kwargs.keys()))
                except Exception as e2:
                    logger.error(f"Failed to initialize PaddleOCR with fallback: {e2}")
                    self._initialized = False
                    # Do not raise; allow app to start with OCR unavailable
        except Exception as e:
            logger.error(f"Failed to initialize OCR processor: {e}")
            self._initialized = False
            # Do not raise here; higher-level code checks `is_available`
    
    @property
    def is_available(self) -> bool:
        """Check if OCR processor is available and initialized."""
        return self._initialized and self.ocr is not None
    
    def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for better OCR results.
        
        Args:
            image: Input image as numpy array
            
        Returns:
            Preprocessed image
        """
        try:
            # Convert to grayscale if needed
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image
            
            # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)
            
            # Denoise
            denoised = cv2.fastNlMeansDenoising(enhanced, h=10)
            
            return denoised
            
        except Exception as e:
            logger.warning(f"Image preprocessing failed: {e}, using original image")
            return image
    
    def extract_text_from_image(self, image: np.ndarray, 
                                 apply_preprocessing: bool = True,
                                 include_blocks: bool = False) -> Tuple[str, float, List[OCRTextBlock]]:
        """
        Extract text from a single image.
        
        Args:
            image: Input image as numpy array or PIL Image
            apply_preprocessing: Whether to apply preprocessing
            
        Returns:
            Tuple of (extracted_text, confidence_score)
        """
        if not self.is_available:
            raise RuntimeError("OCR processor not initialized")
        
        try:
            # Convert PIL Image to numpy array if needed
            if isinstance(image, Image.Image):
                image = np.array(image)
            
            # Preprocess if requested
            if apply_preprocessing:
                image = self._preprocess_image(image)

            # Ensure image has 3 color channels (BGR) and proper dtype for Paddle/PaddleX pipelines
            try:
                if isinstance(image, np.ndarray):
                    # grayscale -> convert to BGR
                    if image.ndim == 2:
                        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
                    # RGBA/BGRA -> convert to BGR
                    elif image.shape[2] == 4:
                        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
                    # ensure uint8
                    if image.dtype != np.uint8:
                        image = image.astype(np.uint8)
                else:
                    # fallback: convert PIL Image to numpy BGR
                    if isinstance(image, Image.Image):
                        arr = np.array(image.convert('RGB'))
                        image = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            except Exception as e:
                logger.warning(f"Failed to normalize image channels: {e}")
            
            # Run OCR — support multiple paddleocr versions
            start_time = datetime.utcnow()
            try:
                # newer/older APIs may accept different kwargs; try with 'cls' first
                result = self.ocr.ocr(image, cls=True)
            except TypeError:
                # fallback to call without 'cls'
                result = self.ocr.ocr(image)
            processing_time = (datetime.utcnow() - start_time).total_seconds()
            
            # Parse results
            text_parts = []
            confidences = []
            blocks: List[OCRTextBlock] = []
            
            if result and result[0]:
                for line in result[0]:
                    text_parts.append(line[1][0])
                    confidences.append(line[1][1])
                    if include_blocks and len(line) >= 2:
                        blocks.append(
                            OCRTextBlock(
                                page_index=1,
                                text=line[1][0],
                                confidence=float(line[1][1]) if line[1][1] is not None else None,
                                bbox=line[0].tolist() if hasattr(line[0], "tolist") else line[0],
                            )
                        )
            
            extracted_text = "\n".join(text_parts)
            avg_confidence = np.mean(confidences) if confidences else 0.0
            
            logger.debug(f"OCR extraction completed in {processing_time:.2f}s, "
                        f"confidence: {avg_confidence:.3f}")
            
            return extracted_text, float(avg_confidence), blocks
            
        except Exception as e:
            # Detect oneDNN / paddle static runtime conversion errors and
            # provide a fallback using pytesseract if available so extraction
            # can still succeed on CPU-only machines.
            msg = str(e) or ""
            if (
                isinstance(e, NotImplementedError)
                or "onednn" in msg.lower()
                or "ConvertPirAttribute2RuntimeAttribute" in msg
            ):
                logger.warning(f"Paddle oneDNN/runtime error detected: {e}. Attempting pytesseract fallback.")
                try:
                    import pytesseract
                    from PIL import Image as PILImage

                    tesseract_cmd = _configure_tesseract_cmd()
                    if not tesseract_cmd:
                        raise RuntimeError(
                            "Tesseract executable not found. Install Tesseract OCR or set TESSERACT_CMD."
                        )

                    # Convert to RGB PIL Image
                    if isinstance(image, np.ndarray):
                        pil_img = PILImage.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                    elif isinstance(image, Image.Image):
                        pil_img = image.convert("RGB")
                    else:
                        pil_img = PILImage.fromarray(image)

                    # Use both German + English if available
                    try:
                        text = pytesseract.image_to_string(pil_img, lang="deu+eng")
                    except pytesseract.TesseractError:
                        text = pytesseract.image_to_string(pil_img)

                    logger.info("pytesseract fallback completed")
                    return text, 0.0, []
                except Exception as fallback_err:
                    logger.error(f"pytesseract fallback failed: {fallback_err}")

            logger.error(f"Error during OCR extraction: {e}")
            raise
    
    def extract_from_pdf(self, pdf_path: str, 
                         page_numbers: Optional[List[int]] = None,
                         dpi: int = 200) -> OCRResult:
        """
        Extract text from PDF file.
        
        Args:
            pdf_path: Path to PDF file
            page_numbers: Specific pages to extract (default: all)
            dpi: DPI for PDF conversion
            
        Returns:
            OCRResult object with extracted text
        """
        if not self.is_available:
            raise RuntimeError("OCR processor not initialized")
        
        if convert_from_path is None:
            raise ImportError("pdf2image not installed. Install with: pip install pdf2image")
        
        try:
            start_time = datetime.utcnow()
            
            # Convert PDF to images
            logger.info(f"Converting PDF to images: {pdf_path}")
            images = convert_from_path(pdf_path, dpi=dpi)
            
            if page_numbers:
                images = [images[i-1] for i in page_numbers if i <= len(images)]
            
            logger.info(f"Converted {len(images)} pages from PDF")
            
            # Extract text from each page
            all_texts = []
            all_confidences = []
            all_blocks: List[OCRTextBlock] = []

            for page_num, image in enumerate(images, start=1):
                try:
                    text, confidence, blocks = self.extract_text_from_image(image, include_blocks=True)
                    all_texts.append(f"--- Page {page_num} ---\n{text}")
                    all_confidences.append(confidence)
                    for block in blocks:
                        block.page_index = page_num
                    all_blocks.extend(blocks)
                    logger.debug(f"Extracted page {page_num}/{len(images)}")
                except Exception as e:
                    logger.error(f"Error processing page {page_num}: {e}")
                    all_texts.append(f"--- Page {page_num} [ERROR] ---")
            
            combined_text = "\n\n".join(all_texts)
            avg_confidence = np.mean(all_confidences) if all_confidences else 0.0
            
            processing_time_ms = (datetime.utcnow() - start_time).total_seconds() * 1000
            
            return OCRResult(
                raw_text=combined_text,
                confidence=float(avg_confidence),
                page_count=len(images),
                processing_time_ms=processing_time_ms,
                text_blocks=all_blocks,
            )
            
        except Exception as e:
            logger.error(f"Error processing PDF: {e}")
            raise
    
    async def extract_from_file_async(self, file_path: str,
                                      file_type: str = "pdf") -> OCRResult:
        """
        Asynchronously extract text from file.
        
        Args:
            file_path: Path to input file
            file_type: Type of file ('pdf' or 'image')
            
        Returns:
            OCRResult object
        """
        if file_type.lower() == "pdf":
            # Run PDF extraction in executor (blocking operation)
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(self._executor, self.extract_from_pdf, file_path)
        else:
            # Load and process image
            loop = asyncio.get_event_loop()
            image = await loop.run_in_executor(self._executor, self._load_image, file_path)
            text, confidence, blocks = await loop.run_in_executor(
                self._executor, 
                self.extract_text_from_image, 
                image,
                True,
                True,
            )
            return OCRResult(
                raw_text=text,
                confidence=confidence,
                page_count=1,
                processing_time_ms=0,
                text_blocks=blocks,
            )
    
    @staticmethod
    def _load_image(image_path: str) -> np.ndarray:
        """Load image from file."""
        return cv2.imread(image_path)
    
    def cleanup(self):
        """Cleanup resources."""
        if self._executor:
            self._executor.shutdown(wait=True)
        logger.info("OCR processor cleaned up")


# Global OCR instance (singleton pattern)
_ocr_instance: Optional[OCRProcessor] = None


def get_ocr_processor(languages: List[str] = None, 
                      use_gpu: bool = False,
                      model_dir: Optional[str] = None) -> OCRProcessor:
    """
    Get or create global OCR processor instance.
    
    Args:
        languages: Language codes
        use_gpu: Use GPU acceleration
        model_dir: Custom model directory
        
    Returns:
        OCRProcessor instance
    """
    global _ocr_instance
    
    if _ocr_instance is None:
        _ocr_instance = OCRProcessor(
            languages=languages,
            use_gpu=use_gpu,
            model_dir=model_dir
        )
    
    return _ocr_instance


def close_ocr_processor():
    """Close and cleanup OCR processor."""
    global _ocr_instance
    if _ocr_instance:
        _ocr_instance.cleanup()
        _ocr_instance = None

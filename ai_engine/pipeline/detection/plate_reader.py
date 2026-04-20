import logging
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

try:
    import cv2
except ImportError:  # pragma: no cover - environment dependent
    cv2 = None

logger = logging.getLogger(__name__)


def _load_easyocr_module():
    try:
        import easyocr

        return easyocr, None
    except Exception as exc:  # pragma: no cover - environment dependent
        return None, exc


class PlateReader:
    """License Plate Recognition using EasyOCR."""

    def __init__(self, languages=None):
        easyocr_module, easyocr_error = _load_easyocr_module()
        print("DEBUG EasyOCR module:", easyocr_module)
        print("DEBUG EasyOCR error:", easyocr_error)
        self.tesseract_cmd = shutil.which("tesseract")
        self.available = easyocr_module is not None or bool(self.tesseract_cmd)
        self._warned_unavailable = False
        self._easyocr_error = easyocr_error
        self.backend = None
        self.reader = None
        if self.available:
            if easyocr_module is not None:
                try:
                    self.reader = easyocr_module.Reader(languages or ["en"], gpu=False)
                    self.backend = "easyocr"
                except Exception as exc:
                    self._easyocr_error = exc
                    if self.tesseract_cmd:
                        self.backend = "tesseract"
                        logger.warning(
                            "EasyOCR is present but could not be initialized (%s). Falling back to the local Tesseract CLI for plate OCR.",
                            exc,
                        )
                    else:
                        logger.warning(
                            "EasyOCR is present but could not be initialized (%s), and Tesseract is unavailable. Plate OCR is disabled.",
                            exc,
                        )
            elif self.tesseract_cmd:
                self.backend = "tesseract"
                logger.warning(
                    "EasyOCR is unavailable in the current interpreter (%s). Falling back to the local Tesseract CLI for plate OCR.",
                    easyocr_error or "module not found",
                )
        else:
            logger.warning(
                "Neither EasyOCR nor Tesseract is available. Plate recognition is disabled; violations will use UNKNOWN plates."
            )

    def read(self, vehicle_crop, track_id=0):
        """Attempts to read a real license plate from a vehicle crop."""
        if vehicle_crop is None or vehicle_crop.size == 0:
            return "UNKNOWN"

        if self.backend is None:
            if not self._warned_unavailable:
                logger.warning(
                    "Skipping plate OCR for track %s because no OCR backend is available.",
                    track_id,
                )
                self._warned_unavailable = True
            return "UNKNOWN"

        plate_regions = self._candidate_plate_regions(vehicle_crop)

        if self.backend == "easyocr":
            for plate_region in plate_regions:
                try:
                    results = self.reader.readtext(
                        plate_region,
                        allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
                    )
                    for (_bbox, text, _prob) in results:
                        clean_text = self._normalize_plate_text(text)
                        if clean_text != "UNKNOWN":
                            return clean_text
                except Exception as exc:
                    logger.warning("EasyOCR failed for track %s: %s", track_id, exc)
            if self.tesseract_cmd:
                for plate_region in plate_regions:
                    plate_text = self._read_with_tesseract(plate_region, track_id)
                    if plate_text != "UNKNOWN":
                        return plate_text
            return "UNKNOWN"

        if self.backend == "tesseract":
            for plate_region in plate_regions:
                plate_text = self._read_with_tesseract(plate_region, track_id)
                if plate_text != "UNKNOWN":
                    return plate_text

        return "UNKNOWN"

    @staticmethod
    def _normalize_plate_text(text):
        clean_text = re.sub(r"[^A-Z0-9]", "", str(text or "").upper())
        if 5 <= len(clean_text) <= 12:
            return clean_text
        return "UNKNOWN"

    def _candidate_plate_regions(self, vehicle_crop):
        h, w = vehicle_crop.shape[:2]
        if h == 0 or w == 0:
            return []

        candidates = []
        seen = set()

        def add_region(region):
            if region is None or region.size == 0:
                return
            key = (region.shape[0], region.shape[1], int(region.mean()) if region.size else 0)
            if key in seen:
                return
            seen.add(key)
            candidates.append(region)

        lower_half = vehicle_crop[int(h * 0.5):, :]
        lower_third = vehicle_crop[int(h * 0.6):, :]
        center_lower = vehicle_crop[int(h * 0.52):int(h * 0.88), int(w * 0.1):int(w * 0.92)]
        add_region(lower_half)
        add_region(lower_third)
        add_region(center_lower)

        for region in self._locate_plate_candidates(vehicle_crop):
            add_region(region)

        add_region(vehicle_crop)
        return candidates

    def _locate_plate_candidates(self, vehicle_crop):
        if cv2 is None:
            return []

        h, w = vehicle_crop.shape[:2]
        if h < 20 or w < 30:
            return []

        lower_band = vehicle_crop[int(h * 0.4):, :]
        band_offset_y = int(h * 0.4)
        gray = cv2.cvtColor(lower_band, cv2.COLOR_BGR2GRAY) if len(lower_band.shape) == 3 else lower_band.copy()
        gray = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        gray = cv2.bilateralFilter(gray, 11, 17, 17)
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)

        edges = cv2.Canny(gray, 60, 180)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

        ranked = []
        for contour in contours:
            x, y, cw, ch = cv2.boundingRect(contour)
            if ch == 0:
                continue
            aspect_ratio = cw / float(ch)
            area = cw * ch
            if aspect_ratio < 2.0 or aspect_ratio > 7.5:
                continue
            if area < 300 or cw < 35 or ch < 10:
                continue

            score = area * min(aspect_ratio, 6.0)
            ranked.append((score, x, y, cw, ch))

        ranked.sort(reverse=True)

        regions = []
        for _score, x, y, cw, ch in ranked[:5]:
            x1 = max(0, int((x / 2) - 8))
            y1 = max(0, int((y / 2) + band_offset_y - 6))
            x2 = min(w, int(((x + cw) / 2) + 8))
            y2 = min(h, int(((y + ch) / 2) + band_offset_y + 6))
            region = vehicle_crop[y1:y2, x1:x2]
            if region.size:
                regions.append(region)
        return regions

    def _read_with_tesseract(self, plate_region, track_id=0):
        if cv2 is None or not self.tesseract_cmd:
            return "UNKNOWN"

        temp_path = None
        try:
            gray = cv2.cvtColor(plate_region, cv2.COLOR_BGR2GRAY) if len(plate_region.shape) == 3 else plate_region
            gray = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            gray = cv2.bilateralFilter(gray, 9, 75, 75)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
            _, thresh = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            inverted = cv2.bitwise_not(thresh)

            variants = [thresh, inverted, clahe]
            for variant in variants:
                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                    temp_path = Path(tmp.name)
                cv2.imwrite(str(temp_path), variant)

                for psm in ("7", "8", "6"):
                    result = subprocess.run(
                        [
                            self.tesseract_cmd,
                            str(temp_path),
                            "stdout",
                            "--psm",
                            psm,
                            "-c",
                            "tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
                        ],
                        capture_output=True,
                        text=True,
                        timeout=6,
                        check=False,
                    )
                    clean_text = self._normalize_plate_text(result.stdout)
                    if clean_text != "UNKNOWN":
                        return clean_text

                try:
                    temp_path.unlink()
                except OSError:
                    pass
                temp_path = None
        except Exception as exc:
            logger.warning("Tesseract OCR failed for track %s: %s", track_id, exc)
        finally:
            if temp_path and temp_path.exists():
                try:
                    temp_path.unlink()
                except OSError:
                    pass

        return "UNKNOWN"

"""
Automatic Number Plate Recognition (ANPR) helpers.
Optimized for Indian traffic-camera footage.

OCR engine priority:
  1. PaddleOCR  (best for structured text like plates)
  2. EasyOCR    (fallback)
When both produce the same result → HIGH confidence.
When they disagree → regex + format correction arbitrates.
"""
import os
import re

import cv2
import numpy as np

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

# ── PaddleOCR ────────────────────────────────────────────────────────────────
try:
    from paddleocr import PaddleOCR
    PADDLEOCR_AVAILABLE = True
except Exception:
    PADDLEOCR_AVAILABLE = False
    print("INFO: paddleocr not installed. Will rely on EasyOCR only.")

# ── EasyOCR ──────────────────────────────────────────────────────────────────
try:
    import easyocr
    EASYOCR_AVAILABLE = True
except Exception:
    EASYOCR_AVAILABLE = False
    print("INFO: easyocr not installed. Plate detection disabled.")


INDIAN_PLATE_RE = re.compile(r"([A-Z]{2})\s*(\d{1,2})\s*([A-Z]{1,3})\s*(\d{4})")
INDIAN_PLATE_OLD_RE = re.compile(r"([A-Z]{2})\s*(\d{2})\s*(\d{4})")

VALID_STATE_CODES = {
    "AN", "AP", "AR", "AS", "BH", "BR", "CH", "CG", "DD", "DL", "DN", "GA",
    "GJ", "HR", "HP", "JK", "JH", "KA", "KL", "LA", "LD", "MH", "ML", "MN",
    "MP", "MZ", "NL", "OD", "OR", "PB", "PY", "RJ", "SK", "TN", "TR", "TS",
    "UK", "UP", "WB",
}

# Registered vehicle density tier (lower number = more vehicles = preferred in ambiguous parses).
# Resolves OCR confusions like LD (Lakshadweep, ~10k vehicles) vs DL (Delhi, ~13M vehicles).
_STATE_TIER = {
    # Tier 1 — very high vehicle density
    "DL": 1, "MH": 1, "UP": 1, "KA": 1, "TN": 1, "RJ": 1, "GJ": 1,
    "AP": 1, "TS": 1, "KL": 1, "HR": 1, "MP": 1, "WB": 1, "PB": 1,
    "BR": 1, "OD": 1, "OR": 1,
    # Tier 2 — medium
    "JH": 2, "CG": 2, "UK": 2, "HP": 2, "JK": 2, "AS": 2, "CH": 2,
    "GA": 2, "PY": 2, "TR": 2, "MN": 2, "ML": 2, "MZ": 2, "NL": 2,
    "AR": 2, "SK": 2, "AN": 2, "DN": 2, "DD": 2, "BH": 2,
    # Tier 3 — very rare (tiny union territories, ~10k vehicles each)
    "LD": 3, "LA": 3,
}

# OCR mistake correction maps
LETTER_TO_DIGIT = str.maketrans(
    {"O": "0", "Q": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "B": "8", "G": "6", "D": "0", "U": "0"}
)
# 0→O is the primary mapping; D is visually similar to 0 at low resolution
# 3→9 and vice-versa is a common OCR confusion on Indian number plates
DIGIT_TO_LETTER = str.maketrans({"0": "O", "1": "I", "2": "Z", "4": "A", "5": "S", "6": "G", "8": "B"})

# Extra visual confusions at low resolution, tried as secondary corrections
# Single-swap fixes:
_DIGIT_FIX_39 = str.maketrans({"3": "9", "9": "3"})  # 3↔9 (very common at low res)
_DIGIT_FIX_09 = str.maketrans({"0": "9"})             # 0→9
_DIGIT_FIX_08 = str.maketrans({"0": "8", "8": "0"})  # 0↔8 (both rounded, easily confused)
# Combined fix — covers "1308"→"1988": 3→9 AND 0→8 simultaneously
_DIGIT_FIX_39_08 = str.maketrans({"3": "9", "0": "8"})
# Legacy alias used in _gen_candidates (kept for compatibility)
_EXTRA_DIGIT_FIX = _DIGIT_FIX_39
_LETTER_OD_FIX   = str.maketrans({"O": "D", "D": "O"})   # O↔D at state-code/series positions

# Applied to the 4-digit number block: 1 is commonly misread as 4 on Indian plates
_NUM_FIX = str.maketrans({"4": "1"})
# Applied to letter-only segments: C and L are visually similar at low resolution
_SERIES_FIX = str.maketrans({"L": "C", "0": "O", "1": "I"})
# I→A in series segment: capital A and I are visually similar at low resolution
# e.g. OCR reads "CI0" (with 0→D fix becomes "CID") but plate has "CAD"
_SERIES_IA_FIX = str.maketrans({"I": "A"})

_easyocr_instance = None
_paddleocr_instance = None
_paddleocr_init_failed = False


def _paddleocr_kwargs():
    """
    Build a conservative PaddleOCR config for small license-plate crops.

    PaddleOCR 3.x enables several document-focused modules and MKL-DNN by
    default. For ANPR on Windows CPU builds this is both slower and more
    brittle, and can trigger oneDNN NotImplementedError during startup.
    """
    return {
        "lang": "en",
        "device": "cpu",
        "use_doc_orientation_classify": False,
        "use_doc_unwarping": False,
        "use_textline_orientation": False,
        "enable_mkldnn": False,
        "cpu_threads": 2,
    }


def _build_paddle_probe_image():
    """
    Create a tiny synthetic text image to verify the runtime can execute one
    OCR inference call. A blank image can return no boxes without proving the
    runtime is healthy.
    """
    canvas = np.full((72, 240, 3), 255, dtype=np.uint8)
    cv2.putText(
        canvas,
        "MH02AB1234",
        (8, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )
    return canvas


def _ensure_bgr(img):
    if img is None:
        return img
    if len(img.shape) == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img


def _run_paddle_raw(ocr, img):
    """
    Run PaddleOCR using whichever API is available in the installed version.

    PaddleOCR 3.x documents `predict()`, while older integrations often expose
    `ocr()`. We support both and normalize the output later.
    """
    img = _ensure_bgr(img)
    errors = []

    predictor = getattr(ocr, "predict", None)
    if callable(predictor):
        for attempt in (
            lambda: predictor(img),
            lambda: predictor(input=img),
            lambda: predictor([img]),
            lambda: predictor(input=[img]),
        ):
            try:
                return "predict", attempt()
            except TypeError:
                continue
            except Exception as exc:
                errors.append(exc)
                break

    legacy = getattr(ocr, "ocr", None)
    if callable(legacy):
        try:
            return "ocr", legacy(img)
        except Exception as exc:
            errors.append(exc)

    if errors:
        raise errors[0]
    raise RuntimeError("PaddleOCR exposes neither predict() nor ocr().")


def _extract_paddle_prediction(item):
    payload = getattr(item, "res", item)
    if isinstance(payload, dict) and isinstance(payload.get("res"), dict):
        payload = payload["res"]

    if not isinstance(payload, dict):
        return [], []

    texts = payload.get("rec_texts") or []
    scores = payload.get("rec_scores") or []
    return texts, scores


def _extract_paddle_text(method, result):
    if not result:
        return None, 0.0

    parts = []
    confs = []

    if method == "ocr":
        if not result or result[0] is None:
            return None, 0.0
        for line in result[0]:
            text, conf = line[1]
            if conf >= 0.15:
                parts.append(text.upper().strip())
                confs.append(conf)
    else:
        records = list(result) if not isinstance(result, list) else result
        for item in records:
            texts, scores = _extract_paddle_prediction(item)
            for text, conf in zip(texts, scores):
                if conf >= 0.15:
                    parts.append(str(text).upper().strip())
                    confs.append(float(conf))

    if not parts:
        return None, 0.0
    return " ".join(parts), sum(confs) / len(confs)


def _get_easyocr():
    global _easyocr_instance
    if _easyocr_instance is None and EASYOCR_AVAILABLE:
        try:
            _easyocr_instance = easyocr.Reader(["en"], gpu=False, verbose=False)
        except Exception as exc:
            print(f"EasyOCR init error: {exc}")
    return _easyocr_instance


def _get_paddleocr():
    global _paddleocr_instance, _paddleocr_init_failed, PADDLEOCR_AVAILABLE
    if _paddleocr_init_failed:
        return None
    if _paddleocr_instance is None and PADDLEOCR_AVAILABLE:
        try:
            inst = PaddleOCR(**_paddleocr_kwargs())
            # Verify inference actually works before marking as ready.
            # On some Windows installs PaddleOCR loads but throws a C++ error
            # on every inference call — detect this early and fall back to EasyOCR.
            _test = _build_paddle_probe_image()
            _run_paddle_raw(inst, _test)
            _paddleocr_instance = inst
            print("PaddleOCR loaded and verified.")
        except Exception as exc:
            _paddleocr_init_failed = True
            PADDLEOCR_AVAILABLE = False
            print(
                f"PaddleOCR disabled (inference test failed): "
                f"{type(exc).__name__}. Using EasyOCR only."
            )
    return _paddleocr_instance


def prewarm_ocr():
    """
    Pre-initialize both OCR engines in background threads so they are ready
    before any video processing starts.  Call this from AppConfig.ready().
    """
    import threading
    import numpy as np

    def _warm():
        try:
            paddle = _get_paddleocr()
            if paddle:
                print("PaddleOCR warmed up.")
            easy = _get_easyocr()
            if easy:
                dummy = np.ones((60, 200, 3), dtype=np.uint8) * 200
                easy.readtext(dummy, detail=0)
                print("EasyOCR warmed up.")
        except Exception as exc:
            print(f"OCR prewarm error (non-fatal): {exc}")

    t = threading.Thread(target=_warm, daemon=True, name="ocr-prewarm")
    t.start()


# ── Plate format parsing ──────────────────────────────────────────────────────

def _coerce_letters(value):
    candidate = value.translate(DIGIT_TO_LETTER)
    return candidate if candidate.isalpha() else None


def _coerce_digits(value):
    candidate = value.translate(LETTER_TO_DIGIT)
    return candidate if candidate.isdigit() else None


def _format_score(district_len, series_len):
    district_score = 8 if district_len == 2 else 5
    if series_len == 2:
        series_score = 8
    elif series_len == 1:
        series_score = 6
    elif series_len == 3:
        series_score = 4
    else:
        series_score = 2
    return district_score + series_score


def _state_score(state):
    """Higher score = more common state = prefer this parse in ambiguous cases."""
    return (4 - _STATE_TIER.get(state, 2)) * 10  # tier-1→30, tier-2→20, tier-3→10


def _parse_one(s):
    """
    Try to parse cleaned string s as an Indian plate.
    Returns (score, plate_string) or (0, None).
    score encodes match quality × state population weight.
    """
    # ── Direct regex ──────────────────────────────────────────────────────────
    match = INDIAN_PLATE_RE.search(s)
    if match:
        state, district, series, number = match.groups()
        if state in VALID_STATE_CODES:
            return 200 + _state_score(state) + _format_score(len(district), len(series)), f"{state}{district}{series}{number}"

    match = INDIAN_PLATE_OLD_RE.search(s)
    if match:
        state, district, number = match.groups()
        if state in VALID_STATE_CODES:
            return 200 + _state_score(state) + _format_score(len(district), 0), f"{state}{district}{number}"

    # ── Positional coercion (mixed letter/digit segments) ─────────────────────
    exact_c, corr_c = [], []
    for dl in (1, 2):
        for sl in (0, 1, 2, 3):
            if 2 + dl + sl + 4 != len(s):
                continue
            if sl == 0 and dl != 2:
                continue
            st = s[:2]
            di = s[2:2 + dl]
            se = s[2 + dl:2 + dl + sl]
            nu = s[-4:]
            valid_se = not se or se.isalpha()
            if st.isalpha() and di.isdigit() and valid_se and nu.isdigit():
                if st in VALID_STATE_CODES:
                    exact_c.append((200 + _state_score(st) + _format_score(dl, sl), f"{st}{di}{se}{nu}"))
                continue
            cst = _coerce_letters(st)
            cdi = _coerce_digits(di)
            cse = _coerce_letters(se) if se else ""
            cnu = _coerce_digits(nu)
            if not cst or not cdi or cnu is None:
                continue
            if sl > 0 and not cse:
                continue
            # Reject if the number block starts with a letter — indicates a wrong
            # structural split (truncated plate where a series letter leaked into
            # the number position), not a simple OCR digit error.
            if nu[0].isalpha():
                continue
            if cst not in VALID_STATE_CODES:
                continue
            corr_c.append((100 + _state_score(cst) + _format_score(dl, sl), f"{cst}{cdi}{cse}{cnu}"))

    if exact_c:
        return max(exact_c, key=lambda x: x[0])
    if corr_c:
        return max(corr_c, key=lambda x: x[0])
    return 0, None


def _gen_candidates(cleaned):
    """
    Yield (candidate_string, penalty) pairs in priority order.

    penalty is subtracted from the parse score so fewer corrections
    are preferred over more corrections at equal state scores.

    Corrections applied:
      state_rev  — swap first 2 chars (DL↔LD)      cost 5
      series_fix — L→C in middle segment             cost 5
      num_fix    — 4→1 in last 4 chars               cost 5
      strip      — remove one char from pos 2–5      cost 20
                   (only when reversed state is more common)
    """
    tail_fixed = cleaned[-4:].translate(_NUM_FIX)
    has_num = tail_fixed != cleaned[-4:]
    middle = cleaned[2:-4]
    middle_fix = middle.translate(_SERIES_FIX)
    has_lc = middle_fix != middle
    rev = cleaned[1] + cleaned[0] + cleaned[2:]  # state-reversed string

    # Check whether strips are warranted:
    # only when reversing the state gives a more common state code.
    orig_tier = _STATE_TIER.get(cleaned[:2], 2)
    rev_tier = _STATE_TIER.get(rev[:2], 2)
    # Strips only make sense when the string is longer than a standard 10-char plate,
    # i.e. OCR injected an extra character. For 10-char strings, the state_rev alone
    # is enough (no extra char to remove).
    do_strips = (rev_tier < orig_tier) and (len(cleaned) > 10)

    # ── Candidate order: strips FIRST (gated by do_strips so safe), then combos,
    #    singles, original last.
    #
    # Strip penalty = 0: strips are already gated by do_strips (only runs when
    # the reversed state is more common, e.g. LD→DL). Within that gate they are
    # reliable corrections and should not be penalised extra.
    # Non-strip corrections carry a small penalty (5 per fix) so the original
    # is preferred when no fix is needed.

    if do_strips:
        for pos in (2, 3, 4, 5):
            if not (pos < len(cleaned) - 4 and len(cleaned) - 1 >= 8):
                continue
            sv = cleaned[:pos] + cleaned[pos + 1:]       # stripped original
            sv_rev = sv[1] + sv[0] + sv[2:]              # stripped + state_rev
            sv_mid = sv_rev[2:-4]
            # 4-way: strip + state_rev + series_fix + num_fix
            if has_num and has_lc:
                yield sv_rev[:2] + sv_mid.translate(_SERIES_FIX) + tail_fixed, 0
            # 3-way combos
            if has_lc:
                # When tail has a known error (has_num) but we're not fixing it here,
                # penalise so the 4-way (with num_fix) is preferred.
                yield sv_rev[:2] + sv_mid.translate(_SERIES_FIX) + sv_rev[-4:], 10 if has_num else 0
            if has_num:
                # Penalise if series_fix was available but not applied (L stripped
                # instead of corrected → prefer the series_fix variant).
                yield sv_rev[:-4] + tail_fixed, 10 if has_lc else 0
            # 2-way combos — penalise if we know either fix was needed but omitted
            yield sv_rev, (10 if has_num else 0) + (5 if has_lc else 0)
            if has_num:
                yield sv[:-4] + tail_fixed, 10 if has_lc else 0
            # 1-way
            yield sv, (10 if has_num else 0) + (5 if has_lc else 0)

    # Triple (no strip): state_rev + series_fix + num_fix
    if has_num and has_lc:
        yield rev[:2] + middle_fix + tail_fixed, 15
    # Doubles (no strip)
    if has_lc:
        yield rev[:2] + middle_fix + rev[-4:], 10   # state_rev + series_fix
    if has_num:
        yield rev[:-4] + tail_fixed, 10              # state_rev + num_fix
    if has_num and has_lc:
        yield cleaned[:2] + middle_fix + tail_fixed, 10  # series_fix + num_fix
    # Singles
    yield rev, 5                                      # state_rev only
    if has_lc:
        yield cleaned[:2] + middle_fix + cleaned[-4:], 5  # series_fix only
    if has_num:
        yield cleaned[:-4] + tail_fixed, 5           # num_fix only

    # ── Low-resolution visual confusion fixes (higher penalty — less reliable) ─
    # O↔D at state-code positions (both look similar at < 30px character height)
    state_od = cleaned[:2].translate(_LETTER_OD_FIX)
    if state_od != cleaned[:2]:
        od_str = state_od + cleaned[2:]
        yield od_str, 15
        if has_num:
            yield od_str[:-4] + tail_fixed, 20
        if has_lc:
            yield state_od + middle_fix + cleaned[-4:], 20
        if has_num and has_lc:
            yield state_od + middle_fix + tail_fixed, 25

    # 3↔9 in number block — common at low resolution on Indian plates
    tail_39 = cleaned[-4:].translate(_DIGIT_FIX_39)
    if tail_39 != cleaned[-4:]:
        yield cleaned[:-4] + tail_39, 15
        if has_lc:
            yield cleaned[:2] + middle_fix + tail_39, 20
        if state_od != cleaned[:2]:
            yield state_od + cleaned[2:-4] + tail_39, 20

    # 0→9 in number block (0 and 9 rounded, easily confused)
    tail_09 = cleaned[-4:].translate(_DIGIT_FIX_09)
    if tail_09 != cleaned[-4:] and tail_09 != tail_39:
        yield cleaned[:-4] + tail_09, 15
        if has_lc:
            yield cleaned[:2] + middle_fix + tail_09, 20

    # 0↔8 in number block (both rounded digits, common low-res confusion)
    tail_08 = cleaned[-4:].translate(_DIGIT_FIX_08)
    if tail_08 != cleaned[-4:]:
        yield cleaned[:-4] + tail_08, 15
        if has_lc:
            yield cleaned[:2] + middle_fix + tail_08, 20

    # Combined 3→9 + 0→8 simultaneously — covers "1308"→"1988" type errors
    tail_39_08 = cleaned[-4:].translate(_DIGIT_FIX_39_08)
    if tail_39_08 not in (cleaned[-4:], tail_39, tail_08):
        yield cleaned[:-4] + tail_39_08, 20
        if has_lc:
            yield cleaned[:2] + middle_fix + tail_39_08, 25
        if state_od != cleaned[:2]:
            yield state_od + cleaned[2:-4] + tail_39_08, 25

    # 0→D in middle segment (series letters): digit 0 misread as D at low resolution
    # e.g. "SCA0" (coerced to "SCAO") should be "SCAD" → yield "SCAD" variant
    # Penalty is 25 (not 20) when the number block still has uncorrected suspicious digits
    # (3 in last 4 chars), since real plates with 3 in the last group are far less common
    # than 3→9 OCR confusion on Indian plates.
    middle_0d = middle.replace('0', 'D')
    if middle_0d != middle:
        _0d_base_penalty = 25 if tail_39 != cleaned[-4:] else 20
        yield cleaned[:2] + middle_0d + cleaned[-4:], _0d_base_penalty
        if has_num:
            yield cleaned[:2] + middle_0d + tail_fixed, _0d_base_penalty + 5
        if tail_39 != cleaned[-4:]:
            yield cleaned[:2] + middle_0d + tail_39, 20
        if state_od != cleaned[:2]:
            yield state_od + middle_0d + cleaned[-4:], _0d_base_penalty
            if tail_39 != cleaned[-4:]:
                yield state_od + middle_0d + tail_39, 20

    # O↔D in middle segment (series letters): e.g. OCR reads "OAD" → should be "DAD"
    middle_od = middle.translate(_LETTER_OD_FIX)
    if middle_od != middle:
        yield cleaned[:2] + middle_od + cleaned[-4:], 20
        if has_num:
            yield cleaned[:2] + middle_od + tail_fixed, 25
        if tail_39 != cleaned[-4:]:
            yield cleaned[:2] + middle_od + tail_39, 30

    # I→A in middle segment: capital I misread where A was written (visually similar at low res).
    # Combined with 0→D covers e.g. "CI0" → "CAD" (OCR: DL5CI01380 → DL5CAD1980).
    # Penalty is kept equal to the standalone 0→D fix (20) because I→A and 0→D together
    # represent a single "mixed alpha/digit series coercion" — not two independent errors.
    middle_ia = middle.translate(_SERIES_IA_FIX)
    if middle_ia != middle:
        yield cleaned[:2] + middle_ia + cleaned[-4:], 20
        if has_num:
            yield cleaned[:2] + middle_ia + tail_fixed, 25
        if tail_39 != cleaned[-4:]:
            yield cleaned[:2] + middle_ia + tail_39, 20  # I→A + 3→9: same penalty tier
        # Combine I→A with 0→D (both are series coercion errors, single-penalty tier)
        middle_ia_0d = middle_ia.replace('0', 'D')
        if middle_ia_0d != middle_ia:
            yield cleaned[:2] + middle_ia_0d + cleaned[-4:], 20
            if has_num:
                yield cleaned[:2] + middle_ia_0d + tail_fixed, 25
            if tail_39 != cleaned[-4:]:
                yield cleaned[:2] + middle_ia_0d + tail_39, 15  # I→A + 0→D + 3→9: series coercion + digit fix

    # Original — zero penalty (always tried, highest inherent score for clean input)
    yield cleaned, 0


def _parse_plate(raw_text):
    """
    Parse & validate raw OCR text into a normalised Indian plate number.

    Handles common OCR errors including EasyOCR's last-character truncation:
    when the cleaned string is one digit short of a valid plate length,
    all 10 digit completions are tried (DL5CAD198 → DL5CAD1988 etc).
    """
    if not raw_text:
        return None
    cleaned = re.sub(r"[^A-Z0-9]", "", raw_text.upper())
    if len(cleaned) < 7:
        return None

    def _try_all(s):
        best_score = -1
        best_plate = None
        seen = set()
        for candidate, penalty in _gen_candidates(s):
            if candidate in seen:
                continue
            seen.add(candidate)
            score, plate = _parse_one(candidate)
            eff = score - penalty
            if eff > best_score:
                best_score = eff
                best_plate = plate
        return best_score, best_plate

    # Normal path — return the best parse found
    best_score, plate = _try_all(cleaned)
    if plate:
        return plate

    # Truncation recovery: EasyOCR sometimes drops the last character.
    # If the cleaned string is 8–9 chars and matches a plate pattern with
    # the last digit missing, try all 10 digit completions.
    # Only accept when one completion scores clearly above the rest (>= 20-point gap)
    # OR when only one completion parses at all.
    TRUNC_RE = re.compile(
        r"^[A-Z]{2}\d{1,2}[A-Z]{1,3}\d{2,3}$"  # 8–9 chars: plate minus 1–2 trailing digits
    )
    if 7 <= len(cleaned) <= 9 and TRUNC_RE.match(cleaned):
        completions = {}
        for digit in "0123456789":
            s, p = _try_all(cleaned + digit)
            if p:
                completions[p] = max(completions.get(p, -999), s)
        if len(completions) == 1:
            # Exactly one valid completion — return it (low confidence)
            return next(iter(completions))
        if len(completions) > 1:
            # Multiple completions — pick highest score only if it's clearly dominant
            sorted_c = sorted(completions.items(), key=lambda x: x[1], reverse=True)
            if sorted_c[0][1] - sorted_c[1][1] >= 20:
                return sorted_c[0][0]
            # All completions are equally valid (ambiguous last digit).
            # Fall through to _truncation_disambiguate — caller will resolve
            # using PaddleOCR raw text.
            return _TRUNCATION_AMBIGUOUS
        # Also try completing with 2 missing digits if 8 chars
        if len(cleaned) <= 8:
            completions2 = {}
            for d1 in "0123456789":
                for d2 in "0123456789":
                    s, p = _try_all(cleaned + d1 + d2)
                    if p:
                        completions2[p] = max(completions2.get(p, -999), s)
            if len(completions2) == 1:
                return next(iter(completions2))

    return None


# Sentinel: truncation recovery found multiple equally-valid completions.
# The caller should try to resolve using a second OCR engine.
_TRUNCATION_AMBIGUOUS = "__AMBIGUOUS__"


def _truncation_disambiguate(partial_text, hint_text):
    """
    partial_text: raw OCR text that was 1 digit short (e.g. "DL 5C AD 198")
    hint_text:    raw text from a second OCR engine to extract the missing digit

    Returns the disambiguated plate string, or None.
    """
    if not hint_text or not partial_text:
        return None
    cleaned_hint = re.sub(r"[^A-Z0-9]", "", hint_text.upper())
    cleaned_partial = re.sub(r"[^A-Z0-9]", "", partial_text.upper())
    # If the hint is complete, just parse it directly
    if len(cleaned_hint) > len(cleaned_partial):
        p = _parse_plate_no_disambiguate(cleaned_hint)
        if p and p != _TRUNCATION_AMBIGUOUS:
            return p
    # Try appending each trailing digit from the hint
    for ch in reversed(cleaned_hint):
        if ch.isdigit():
            candidate = cleaned_partial + ch
            p = _parse_plate_no_disambiguate(candidate)
            if p and p != _TRUNCATION_AMBIGUOUS:
                return p
    return None


def _parse_plate_no_disambiguate(raw_text):
    """Like _parse_plate but never returns _TRUNCATION_AMBIGUOUS — returns None instead."""
    result = _parse_plate(raw_text)
    if result == _TRUNCATION_AMBIGUOUS:
        return None
    return result


def _line_best_raw_text(img):
    """PaddleOCR-primary: returns best raw text for a single plate line."""
    paddle_raw, paddle_conf = _run_paddleocr(img)
    if paddle_raw and paddle_conf >= 0.50:
        return paddle_raw
    # Fallback to EasyOCR only if PaddleOCR failed or very low confidence
    easy_raw, easy_conf = _run_easyocr(img)
    if paddle_raw and easy_raw:
        return paddle_raw if paddle_conf >= easy_conf else easy_raw
    return paddle_raw or easy_raw


def _combine_two_line_texts(top_text, bottom_text):
    if not top_text or not bottom_text:
        return None
    top_clean = re.sub(r"[^A-Z0-9]", "", top_text.upper())
    bottom_clean = re.sub(r"[^A-Z0-9]", "", bottom_text.upper())
    if not top_clean or not bottom_clean:
        return None
    number = _coerce_digits(bottom_clean)
    if not number or len(number) != 4:
        return None
    combined = f"{top_clean}{number}"
    return _parse_plate(combined)


# ── OCR backends ──────────────────────────────────────────────────────────────

def _pad_for_easyocr(img):
    """
    Add asymmetric white padding: heavy on right, moderate elsewhere.
    EasyOCR's text detector clips the rightmost character when text is
    near the image edge. 80px right padding consistently recovers the
    last digit that would otherwise be truncated.

    For plate-aspect-ratio images (wide, short) use minimal vertical padding
    so spurious content above/below the plate doesn't confuse CRAFT.
    """
    h, w = img.shape[:2]
    aspect = w / max(h, 1)
    if aspect >= 2.5:
        # Tight plate crop: minimal vertical padding, heavy horizontal
        pad_top = max(4, int(h * 0.05))
        pad_bot = max(4, int(h * 0.05))
    else:
        pad_top = max(12, int(h * 0.15))
        pad_bot = max(12, int(h * 0.15))
    pad_left = max(10, int(w * 0.06))
    pad_right = max(80, int(w * 0.30))   # heavy right padding — prevents last-char truncation
    fill = 255 if len(img.shape) == 2 else (255, 255, 255)
    return cv2.copyMakeBorder(img, pad_top, pad_bot, pad_left, pad_right,
                               cv2.BORDER_CONSTANT, value=fill)


def _run_easyocr(img, aggressive=False):
    """
    Run EasyOCR and return (raw_text, confidence) or (None, 0).

    Returns raw OCR text only when it contains enough alphanumeric characters
    to plausibly be a plate (≥5 chars after stripping spaces).  Garbage like
    '33 3 0' or 'EM' is suppressed here so it doesn't pollute the pipeline.
    """
    reader = _get_easyocr()
    if reader is None:
        return None, 0.0

    padded = _pad_for_easyocr(img)

    # Adaptive mag_ratio — prevent OOM on large images
    ph, pw = padded.shape[:2]
    if ph >= 150:
        base_mag = 1.0
    elif ph >= 80:
        base_mag = 1.5
    else:
        base_mag = 2.0

    def _readtext(mag):
        try:
            return reader.readtext(
                padded,
                detail=1,
                paragraph=True,
                allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 -",
                min_size=2,
                text_threshold=0.20,
                low_text=0.10,
                width_ths=1.5,
                contrast_ths=0.1,
                adjust_contrast=0.5,
                mag_ratio=mag,
            )
        except Exception:
            return []

    def _extract(results):
        if not results:
            return None, 0.0
        parts = []
        for r in results:
            txt = str(r[1]).upper().strip()
            conf = float(r[2]) if len(r) > 2 else 0.60
            if conf >= 0.05 and txt:
                parts.append((txt, conf))
        if not parts:
            return None, 0.0
        text = " ".join(p[0] for p in parts).strip()
        # Suppress clearly non-plate output: < 5 alphanumeric chars
        if len(re.sub(r'[^A-Z0-9]', '', text)) < 5:
            return None, 0.0
        return (text or None), sum(p[1] for p in parts) / len(parts)

    text, conf = _extract(_readtext(base_mag))
    if text:
        parsed = _parse_plate(text)
        if parsed:   # valid plate or ambiguous truncation → return
            return text, conf

    # Aggressive: only if explicitly requested and image is small enough
    if aggressive and ph < 150:
        agg_mag = min(base_mag * 1.5, 2.5)
        text2, conf2 = _extract(_readtext(agg_mag))
        if text2:
            parsed2 = _parse_plate(text2)
            if parsed2:
                return text2, conf2
        # Return longer raw text for truncation disambiguation
        raw1 = len(re.sub(r'[^A-Z0-9]', '', text or ''))
        raw2 = len(re.sub(r'[^A-Z0-9]', '', text2 or ''))
        if raw2 > raw1:
            return text2, conf2

    return text, conf


def _run_paddleocr(img):
    """Run PaddleOCR and return (raw_text, confidence) or (None, 0)."""
    ocr = _get_paddleocr()
    if ocr is None:
        return None, 0.0
    try:
        method, result = _run_paddle_raw(ocr, img)
        return _extract_paddle_text(method, result)
    except Exception:
        return None, 0.0


def _run_ocr(img):
    """Legacy single-engine OCR. Uses PaddleOCR as primary engine."""
    text, _ = _run_paddleocr(img)
    if text:
        return text
    text, _ = _run_easyocr(img)
    return text


def _ocr_ensemble(img, aggressive=False):
    """
    Run EasyOCR (primary) then PaddleOCR (secondary only if needed).

    Fast path: if EasyOCR returns a valid parsed plate, return immediately
    without running PaddleOCR — saves ~200-400 ms per call on CPU.

    Returns: (plate_number | None, confidence_level)
    """
    import logging as _logging
    _log = _logging.getLogger(__name__)

    # ── EasyOCR primary ──────────────────────────────────────────────────────
    easy_raw, easy_conf = _run_easyocr(img, aggressive=aggressive)
    easy_plate = _parse_plate(easy_raw) if easy_raw else None

    # Fast exit: clear valid plate from EasyOCR → skip PaddleOCR entirely
    if easy_plate and easy_plate != _TRUNCATION_AMBIGUOUS:
        level = 'medium' if easy_conf >= 0.15 else 'low'
        _log.debug("ANPR EasyOCR: %s [%s]", easy_plate, level)
        return easy_plate, level

    # ── PaddleOCR secondary ───────────────────────────────────────────────────
    paddle_raw, paddle_conf = _run_paddleocr(img)
    paddle_plate = _parse_plate(paddle_raw) if paddle_raw else None

    # Truncation disambiguation
    if easy_plate == _TRUNCATION_AMBIGUOUS:
        easy_plate = _truncation_disambiguate(easy_raw, paddle_raw)

    if paddle_plate == _TRUNCATION_AMBIGUOUS:
        paddle_plate = _truncation_disambiguate(paddle_raw, easy_raw)

    # Both agree → high confidence
    if easy_plate and paddle_plate and easy_plate == paddle_plate:
        _log.debug("ANPR AGREED: %s", easy_plate)
        return easy_plate, 'high'

    if easy_plate and not paddle_plate:
        return easy_plate, 'medium' if easy_conf >= 0.15 else 'low'

    if paddle_plate and not easy_plate:
        return paddle_plate, 'medium' if paddle_conf >= 0.15 else 'low'

    if easy_plate and paddle_plate:
        winner = easy_plate if easy_conf >= paddle_conf else paddle_plate
        return winner, 'medium'

    return None, 'low'


# ── Image preprocessing ───────────────────────────────────────────────────────

def _upscale(img, target_h=120, min_w=200):
    """
    Upscale small plate images; use INTER_LANCZOS4 for tiny crops.

    target_h=120 / min_w=200 — tuned so the upscaled image stays under
    ~150×500 px before EasyOCR/PaddleOCR apply their own internal
    magnification (mag_ratio).  Larger images cause OOM segfaults in
    the OCR C++ backends on CPU-only setups.
    """
    h, w = img.shape[:2]
    if h <= 0 or w <= 0:
        return img
    scale = max(target_h / max(h, 1), min_w / max(w, 1), 1.0)
    # Hard cap: never upscale beyond 7× to avoid OOM in OCR backends
    scale = min(scale, 7.0)
    if scale > 1.0:
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        interp = cv2.INTER_LANCZOS4 if h < 40 else cv2.INTER_CUBIC
        img = cv2.resize(img, (new_w, new_h), interpolation=interp)
    return img


def _sharpen(img):
    """
    Apply unsharp masking to improve edge clarity for OCR.
    Stronger sharpening (2.0 vs 1.5) makes rounded digit curves
    (9 vs 3, 8 vs 0) more distinguishable after upscaling.
    """
    blur = cv2.GaussianBlur(img, (0, 0), 2)
    return cv2.addWeighted(img, 2.0, blur, -1.0, 0)


def _gray_enhanced(img):
    img = _upscale(img)
    img = _sharpen(img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img.copy()
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
    return clahe.apply(gray)


def _otsu(img):
    gray = _gray_enhanced(img)
    denoised = cv2.bilateralFilter(gray, 9, 75, 75)
    _, thresh = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh


def _otsu_inv(img):
    gray = _gray_enhanced(img)
    denoised = cv2.bilateralFilter(gray, 9, 75, 75)
    _, thresh = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return thresh


def _deskew_binary(img):
    if img is None or getattr(img, "size", 0) == 0:
        return img
    binary = img if len(img.shape) == 2 else _otsu_inv(img)
    coords = cv2.findNonZero(binary)
    if coords is None or len(coords) < 20:
        return img
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = 90 + angle
    if abs(angle) < 1 or abs(angle) > 35:
        return img
    h, w = binary.shape[:2]
    matrix = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(binary, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _perspective_correct(img):
    """
    Attempt perspective deskew using edge-based corner detection.
    Falls back to original if corners cannot be found reliably.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img.copy()
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 30, 200)
    contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    h, w = img.shape[:2]
    for cnt in contours[:5]:
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4:
            pts = approx.reshape(4, 2).astype("float32")
            # Order: top-left, top-right, bottom-right, bottom-left
            rect = np.zeros((4, 2), dtype="float32")
            s = pts.sum(axis=1)
            rect[0] = pts[np.argmin(s)]
            rect[2] = pts[np.argmax(s)]
            diff = np.diff(pts, axis=1)
            rect[1] = pts[np.argmin(diff)]
            rect[3] = pts[np.argmax(diff)]
            dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype="float32")
            M = cv2.getPerspectiveTransform(rect, dst)
            warped = cv2.warpPerspective(img, M, (w, h))
            return warped
    return img


def _split_two_line_plate(img):
    gray = _gray_enhanced(img)
    binary = _otsu_inv(gray)
    h, _ = binary.shape[:2]
    if h < 45:
        return []

    row_energy = binary.mean(axis=1)
    band_start = int(h * 0.25)
    band_end = int(h * 0.75)
    if band_end - band_start < 10:
        return []

    split_idx = int(np.argmin(row_energy[band_start:band_end]) + band_start)
    if split_idx < int(h * 0.22) or split_idx > int(h * 0.78):
        return []

    top = img[:split_idx, :]
    bottom = img[split_idx:, :]
    if top.shape[0] < 12 or bottom.shape[0] < 12:
        return []
    return [top, bottom]


def _find_plate_like_regions(img):
    """Find likely plate-shaped regions inside a vehicle crop."""
    gray = _gray_enhanced(img)
    grad = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad = cv2.convertScaleAbs(grad)
    grad = cv2.GaussianBlur(grad, (5, 5), 0)
    _, thresh = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (19, 5))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    img_h, img_w = gray.shape[:2]

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w < 20 or h < 10:
            continue
        area = w * h
        if area < 180:
            continue
        aspect_ratio = w / max(h, 1)
        # Indian single-line plates: ~4.5:1  Two-line plates: ~1.5:1
        if aspect_ratio < 0.5 or aspect_ratio > 10.0:
            continue
        if w > img_w * 0.98 or h > img_h * 0.70:
            continue
        pad_x = max(4, int(w * 0.08))
        pad_y = max(3, int(h * 0.18))
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(img_w, x + w + pad_x)
        y2 = min(img_h, y + h + pad_y)
        crop = img[y1:y2, x1:x2]
        if crop.size > 0:
            vertical_bias = 1.0 + ((y + h) / max(img_h, 1)) * 0.35
            two_line_bias = 1.15 if aspect_ratio < 1.8 else 1.0
            score = area * vertical_bias * two_line_bias
            candidates.append((score, crop))

    candidates.sort(key=lambda item: item[0], reverse=True)
    return [crop for _, crop in candidates[:5]]


def _crop_from_bbox(frame, bbox):
    if frame is None or bbox is None:
        return None
    fh, fw = frame.shape[:2]
    try:
        x1, y1, x2, y2 = [int(round(float(coord))) for coord in bbox]
    except (TypeError, ValueError):
        return None
    x1 = max(0, min(fw, x1))
    x2 = max(0, min(fw, x2))
    y1 = max(0, min(fh, y1))
    y2 = max(0, min(fh, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    crop = frame[y1:y2, x1:x2]
    return crop if crop.size > 0 else None


def _get_rois(frame, vehicle_bbox):
    """
    Return vehicle subregions where the plate most likely appears, in priority order.

    Indian plate positions:
      Rear car/truck : lower-center (60–95% height)
      Rear motorcycle: very bottom strip (75–100% height), narrower width
      Front car      : lower-center or middle (40–75% height)
    """
    full = _crop_from_bbox(frame, vehicle_bbox)
    if full is None:
        return []

    h, w = full.shape[:2]
    x_l = int(w * 0.05)
    x_r = int(w * 0.95)
    x_ml = int(w * 0.15)
    x_mr = int(w * 0.85)

    rois = [
        # 1. Bottom strip — rear motorcycle plate (narrow, very low)
        full[int(h * 0.65):, x_ml:x_mr],
        # 2. Lower-center — rear car plate (most common position in Indian traffic cams)
        full[int(h * 0.50):int(h * 0.95), x_l:x_r],
        # 3. Bottom-wide — rear plate wider crop
        full[int(h * 0.60):, x_l:x_r],
        # 4. Mid-lower — front car plate
        full[int(h * 0.35):int(h * 0.75), x_l:x_r],
        # 5. Full crop — fallback
        full,
    ]
    return [
        roi for roi in rois
        if roi is not None and roi.size > 0 and roi.shape[0] >= 10 and roi.shape[1] >= 24
    ]


def _tight_plate_crop(frame, plate_bbox):
    """
    Crop the plate from frame with minimal vertical padding and generous
    horizontal padding to prevent EasyOCR last-character truncation.
    Only used when a dedicated plate detector provides the bbox.
    """
    if frame is None or plate_bbox is None:
        return None
    fh, fw = frame.shape[:2]
    try:
        x1, y1, x2, y2 = [int(round(float(c))) for c in plate_bbox]
    except (TypeError, ValueError):
        return None
    ph = y2 - y1
    pw = x2 - x1
    if ph <= 0 or pw <= 0:
        return None
    # Generous horizontal padding prevents last-char clip; minimal vertical to avoid car-body noise
    pad_x = max(8, int(pw * 0.10))
    pad_y = max(2, int(ph * 0.08))
    x1 = max(0, x1 - pad_x);  x2 = min(fw, x2 + pad_x)
    y1 = max(0, y1 - pad_y);  y2 = min(fh, y2 + pad_y)
    crop = frame[y1:y2, x1:x2]
    return crop if (crop is not None and crop.size > 0) else None


def _candidate_crops(frame, vehicle_bbox, plate_bbox=None):
    candidates = []
    if plate_bbox is not None:
        # Use only the tight plate crop when a dedicated detector found the plate.
        # Adding ROI noise behind a high-confidence plate detection hurts more than it helps.
        plate_crop = _tight_plate_crop(frame, plate_bbox)
        if plate_crop is not None:
            candidates.append(plate_crop)
        # Also try the slightly larger raw crop as backup
        raw_crop = _crop_from_bbox(frame, plate_bbox)
        if raw_crop is not None and raw_crop.shape != getattr(plate_crop, 'shape', None):
            candidates.append(raw_crop)
    else:
        for roi in _get_rois(frame, vehicle_bbox):
            candidates.append(roi)
            candidates.extend(_find_plate_like_regions(roi))

    unique_candidates = []
    seen_shapes = set()
    for crop in candidates:
        if crop is None or crop.size == 0:
            continue
        shape_key = (crop.shape[0], crop.shape[1], int(crop.mean()))
        if shape_key in seen_shapes:
            continue
        seen_shapes.add(shape_key)
        unique_candidates.append(crop)
    return unique_candidates[:6]  # cap at 6 — plate bbox + ROIs + region proposals


def _adaptive_thresh(img):
    """Adaptive Gaussian threshold — handles uneven lighting on yellow/white plates."""
    gray = _gray_enhanced(img)
    denoised = cv2.fastNlMeansDenoising(gray, h=10)
    binary = cv2.adaptiveThreshold(
        denoised, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 15, 8,
    )
    kernel = np.ones((2, 2), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    return binary


def _preprocessing_variants(crop, aggressive=False):
    """
    Yield preprocessing variants of a crop for OCR.

    Fast path (aggressive=False): 2 variants — grayscale, color.
      Only 2 variants keeps the common case fast (~half the OCR calls vs 4).
      The OCR ensemble already has early-exit when EasyOCR succeeds, so
      fewer preprocessing attempts is a big latency win on CPU.
    Slow path (aggressive=True):  adds Otsu, adaptive threshold, perspective-correct, deskew, two-line.

    The caller (detect_plate_with_confidence) only switches to aggressive
    after the fast path finds no result.
    """
    # 1. Grayscale + CLAHE + sharpen — best single variant for plates
    gray = _gray_enhanced(crop)
    yield gray

    # 2. Otsu binary — always in fast path: sharp character edges help
    #    distinguish visually similar digits (9 vs 3, 8 vs 0) that blur
    #    together in grayscale at low resolution.
    yield _otsu(crop)

    # 3. Raw upscaled (color) — fallback; OCR can sometimes read color better
    upscaled = _upscale(crop)
    yield upscaled

    if not aggressive:
        return

    # ── Aggressive variants ───────────────────────────────────────────────────

    # 3. Otsu binary — high-contrast plates (white background, black text)
    yield _otsu(crop)

    # 4. Adaptive threshold — uneven lighting (yellow plates, shadows)
    yield _adaptive_thresh(crop)

    # 5. Two-line split — common for Indian motorcycle plates (MH02 / 4567)
    split_lines = _split_two_line_plate(crop)
    if split_lines:
        top_text = _line_best_raw_text(split_lines[0])
        bottom_text = _line_best_raw_text(split_lines[1])
        combined = _combine_two_line_texts(top_text, bottom_text)
        if combined:
            yield combined

    # 6. Perspective-corrected (expensive — contour search)
    corrected = _perspective_correct(upscaled)
    if corrected is not upscaled:
        yield corrected

    # 7. Inverted Otsu
    inv = _otsu_inv(crop)
    yield inv

    # 8. Deskewed binary
    deskewed = _deskew_binary(inv)
    if deskewed is not None:
        yield deskewed


def detect_plate_number(frame, vehicle_bbox, plate_bbox=None):
    """
    Detect and read a plate from a vehicle region.

    Strategy:
    1. For each candidate crop (plate bbox → ROI heuristics → region proposals):
       a. Try OCR ensemble on each preprocessing variant.
       b. Return the first HIGH-confidence result immediately.
    2. After exhausting crops, return the best MEDIUM result.
    3. Fall back to LOW if nothing better found.

    Returns: plate string or None
    """
    plate, _ = detect_plate_with_confidence(frame, vehicle_bbox, plate_bbox=plate_bbox)
    return plate


def detect_plate_with_confidence(frame, vehicle_bbox, plate_bbox=None):
    """
    Detect and OCR a licence plate from a vehicle region in a video frame.

    Strategy:
      1. If a dedicated plate YOLO bbox is provided, use only that tight crop.
         This is the fast, accurate path.
      2. Otherwise fall back to ROI heuristics.

    Single-phase: no aggressive retry — temporal voting in the processor
    accumulates reads across multiple frames, so one failed frame is fine.
    Aggressive retry only adds garbage reads that pollute the vote pool.

    Returns: (plate_string | None, confidence_level)
             confidence_level: 'high' | 'medium' | 'low'
    """
    if not PADDLEOCR_AVAILABLE and not EASYOCR_AVAILABLE:
        return None, 'low'

    level_scores = {'high': 3.0, 'medium': 1.6, 'low': 0.6}
    crops = _candidate_crops(frame, vehicle_bbox, plate_bbox=plate_bbox)
    if not crops:
        return None, 'low'

    observations = {}
    for crop_index, crop in enumerate(crops):
        crop_multiplier = max(0.7, 1.15 - (crop_index * 0.08))
        for variant in _preprocessing_variants(crop, aggressive=False):
            # Two-line combined text comes back as a string, not an array
            if isinstance(variant, str):
                plate = _parse_plate_no_disambiguate(variant)
                if plate:
                    payload = observations.setdefault(
                        plate, {'score': 0.0, 'count': 0, 'high_hits': 0, 'medium_hits': 0},
                    )
                    payload['score'] += level_scores['medium'] * crop_multiplier
                    payload['count'] += 1
                    payload['medium_hits'] += 1
                continue

            plate, level = _ocr_ensemble(variant, aggressive=False)
            if plate:
                payload = observations.setdefault(
                    plate, {'score': 0.0, 'count': 0, 'high_hits': 0, 'medium_hits': 0},
                )
                payload['score'] += level_scores[level] * crop_multiplier
                payload['count'] += 1
                if level == 'high':
                    payload['high_hits'] += 1
                    # Both engines agreed — early exit, no more variants needed
                    return plate, 'high'
                if level == 'medium':
                    payload['medium_hits'] += 1

    if not observations:
        return None, 'low'

    plate, payload = max(
        observations.items(),
        key=lambda item: (
            item[1]['high_hits'],
            item[1]['medium_hits'],
            item[1]['count'],
            item[1]['score'],
        ),
    )
    if payload['high_hits'] >= 1:
        return plate, 'high'
    if payload['count'] >= 1 and payload['score'] >= 0.4:
        return plate, 'medium'
    return plate, 'low'


def is_available():
    return (PADDLEOCR_AVAILABLE and _get_paddleocr() is not None) or \
           (EASYOCR_AVAILABLE and _get_easyocr() is not None)

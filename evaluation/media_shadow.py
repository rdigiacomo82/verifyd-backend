"""Offline evaluation only. Use isolated, reviewed fixtures and trusted models.
No network access, persistence, or changes to certificate scores.
"""
from collections import Counter
from pathlib import Path
from time import perf_counter


def pdf_signals(path, page_limit=10):
    """Compare the existing pypdf text layer against Docling geometry.
    Nonpainted glyphs can be legitimate OCR. Never infer authorship from them.
    """
    import docling_pdf as d
    from pypdf import PdfReader
    path = Path(path)
    if path.stat().st_size > 8 * 1024**2 or not 1 <= page_limit <= 10:
        raise ValueError("fixture outside evaluation bounds")
    base = PdfReader(str(path))
    if base.is_encrypted:
        raise ValueError("excluded protected document")
    counts = Counter()
    with d.Source.from_file(str(path)) as src, d.Parser(threads=1, max_pending_results=1) as parser:
        doc = parser.load(src)
        pages = parser.page_count(doc)
        if pages != len(base.pages) or not pages:
            raise ValueError("page count mismatch")
        req = d.PageRequest.range(doc, 1, min(page_limit, pages), keep_shapes=False,
                                  keep_bitmaps=False, create_word_cells=False,
                                  create_line_cells=True)
        with parser.run([req]) as run:
            for result in run:
                if not result:
                    raise ValueError("page extraction failed")
                with result.page as page:
                    for cell in page.cells(d.CellKind.char_cells):
                        counts[cell.visibility.name] += 1
                    left = (base.pages[result.page_number - 1].extract_text() or "").split()
                    right = page.text().split()
                    counts["text_disagreements"] += int(left != right)
                    counts["pages_checked"] += 1
        if counts["pages_checked"] != min(page_limit, pages):
            raise ValueError("incomplete extraction")
    return dict(counts, total_pages=pages)


def runtime(model_bytes):
    """Use only a locally reviewed ONNX export with identical preprocessing."""
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(model_bytes, sess_options=options, providers=["CPUExecutionProvider"])


def compare_logits(session, pixels, reference, id2label):
    """Require explicit binary class semantics and compare raw model outputs."""
    import numpy as np
    labels = {int(i): str(v).strip().lower() for i,v in id2label.items()}
    if set(labels) != {0,1} or set(labels.values()) != {"real","fake"}:
        raise ValueError("unverified labels")
    (entry,) = session.get_inputs()
    start = perf_counter()
    (candidate,) = session.run(None, {entry.name: pixels})
    elapsed = perf_counter() - start
    if candidate.shape != (1,2) or reference.shape != candidate.shape:
        raise ValueError("wrong classifier shape")
    if not np.isfinite(candidate).all() or not np.isfinite(reference).all():
        raise ValueError("nonfinite logits")
    if candidate.argmax() != reference.argmax() or not np.allclose(candidate, reference, rtol=1e-4, atol=1e-5):
        raise ValueError("runtime mismatch")
    return {"seconds": elapsed, "max_error": float(np.max(np.abs(candidate-reference)))}


def compare_frame(session, bgr):
    """Caller preloads the approved detector locally with offline weights."""
    import deepfake_detector as df
    import torch
    from PIL import Image
    import cv2
    if df._df_model is None or df._df_model.training:
        raise ValueError("load the reference in evaluation mode first")
    crop = df._detect_face_crop(bgr)
    if crop is None:
        return None
    inputs = df._df_processor(images=Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)), return_tensors="pt")
    with torch.no_grad():
        ref = df._df_model(**inputs).logits.cpu().numpy()
    return compare_logits(session, inputs["pixel_values"].cpu().numpy(), ref, df._df_model.config.id2label)

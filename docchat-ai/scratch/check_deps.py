try:
    import fastapi
    print("fastapi: OK")
except ImportError:
    print("fastapi: MISSING")

try:
    import pydantic
    print("pydantic: OK")
except ImportError:
    print("pydantic: MISSING")

try:
    import torch
    print("torch: OK")
except ImportError:
    print("torch: MISSING")

try:
    import transformers
    from transformers import pipeline
    print("transformers: OK")
except ImportError:
    print("transformers: MISSING")

try:
    import peft
    print("peft: OK")
except ImportError:
    print("peft: MISSING")

try:
    import fitz
    print("fitz (pymupdf): OK")
except ImportError:
    print("fitz (pymupdf): MISSING")

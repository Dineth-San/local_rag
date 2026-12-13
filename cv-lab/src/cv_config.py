"""Settings for the layout parser (layout_parser.py). Edit this file to change behaviour.

You can also override the model for a single run without editing anything:
    uv run python layout_parser.py test.pdf --model yolov8s-doclaynet.pt
"""

# ---------------------------------------------------------------------------
# WHICH LAYOUT MODEL TO USE  <-- edit here
# Keep exactly ONE of these lines active (remove the # from the one you want).
# A path to a weights file, or a file name from the hantian/yolo-doclaynet repo.
# ---------------------------------------------------------------------------
LAYOUT_MODEL = "models/doclaynet_best.pt"        # your own trained model (default)
# LAYOUT_MODEL = "yolov8s-doclaynet.pt"          # the pretrained model from Hugging Face

# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------
DPI = 144                  # page render resolution used for detection
IMGSZ = 1024               # YOLO input size
CONF = 0.25                # minimum confidence for a detected region

# ---------------------------------------------------------------------------
# What to drop
# ---------------------------------------------------------------------------
DROP_CLASSES = {"Page-header", "Page-footer"}   # also try adding "Footnote"
DROP_REFERENCES = True                           # drop everything after the References heading
MIN_PICTURE_AREA_FRAC = 0.02                     # pictures smaller than 2% of the page (logos) are dropped

# ---------------------------------------------------------------------------
# Tables, figures and captions
# ---------------------------------------------------------------------------
CAPTION_MAX_GAP_PT = 70    # a caption within this many points of a table/figure is attached to it
RECOVER_MISSED_CAPTIONS = True  # caption lines in the PDF that no detected block covers
CROP_DPI = 200             # resolution of saved table/figure crops

# ---------------------------------------------------------------------------
# PDF-native handling (see pdf_extract.py)
# ---------------------------------------------------------------------------
TEXT_PAD_PT = 2.0          # words whose centre is within this many points of a box count as inside it
TEXT_MIN_OVERLAP = 0.15    # a word counts as inside a text box if this share of its width overlaps the box
ADD_MISSED_IMAGES = True   # add embedded images that the detector missed
REPEAT_IMAGE_MIN_PAGES = 3 # an embedded image on at least this many pages is treated as decoration
BLANK_STD_THRESHOLD = 2.5  # pictures flatter than this (almost one colour) are dropped
SAVE_PAGE_VIEWS = True     # write annotated page images (use --no-views to skip)

# Caption and figure repairs (layout_parser.py)
MERGE_PICTURE_GAP_PT = 12  # pictures closer than this (e.g. panels of one figure) are merged into one
DEDUPE_OVERLAPS = True     # drop near-duplicate text boxes (two classes on the same text)
DEDUPE_IOU = 0.7           # boxes overlapping at least this much count as duplicates
MERGE_TABLE_GAP_PT = 8     # table boxes closer than this (or overlapping) are merged into one table
MERGE_TABLE_OVERLAP = 0.2  # ... when this share of the smaller box lies inside the other

# ---------------------------------------------------------------------------
# Optional local vision-language model (describes figures, reads tables PyMuPDF cannot)
# Needs a vision model pulled in Ollama, e.g.:  ollama pull qwen2.5vl:3b
# ---------------------------------------------------------------------------
USE_VLM = False            # or pass --vlm on the command line
VLM_MODEL = "qwen2.5vl:3b" # alternatives: "gemma3:4b", "qwen3-vl:4b" (needs a recent Ollama)
VLM_NUM_CTX = 4096         # context window for image requests
VLM_MAX_TOKENS = 250       # hard cap on a figure description (stops runaway generation)
VLM_TABLE_MAX_TOKENS = 700 # cap for tables transcribed by the vision model
VLM_IMAGE_MAX_SIDE = 768   # images are shrunk to this many pixels on the longest side before sending
VLM_TIMEOUT_S = 90         # give up on one image after this long
VLM_KEEP_ALIVE = "30s"     # unload the vision model this long after the last request (frees memory)

# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
CHUNK_TARGET_CHARS = 1000  # start a new chunk once this size would be exceeded
CHUNK_MAX_CHARS = 1500     # hard limit for text chunks
TABLE_MAX_CHARS = 2500     # tables longer than this are split by rows (header repeated)

OUTPUT_DIR = "parsed"
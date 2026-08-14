"""Builds the Assignment II PDF report (Group112.pdf) using reportlab.

Run from the heart_disease_system directory:
    python3 scripts/build_report.py
"""

from __future__ import annotations

import os

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    KeepTogether,
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCR = os.path.join(ROOT, "docs", "screenshots")
OUT_PATH = os.path.join(ROOT, "docs", "Group112_Assignment2_Report.pdf")

styles = getSampleStyleSheet()
styles.add(
    ParagraphStyle(
        name="H1c",
        parent=styles["Heading1"],
        spaceBefore=18,
        spaceAfter=8,
        textColor=colors.HexColor("#16324a"),
    )
)
styles.add(
    ParagraphStyle(
        name="H2c",
        parent=styles["Heading2"],
        spaceBefore=12,
        spaceAfter=6,
        textColor=colors.HexColor("#1d4e73"),
    )
)
styles.add(
    ParagraphStyle(
        name="H3c",
        parent=styles["Heading3"],
        spaceBefore=8,
        spaceAfter=4,
        textColor=colors.HexColor("#2b6a99"),
    )
)
styles.add(
    ParagraphStyle(name="Bodyc", parent=styles["BodyText"], spaceBefore=2, spaceAfter=6, leading=14)
)
styles.add(
    ParagraphStyle(
        name="Small",
        parent=styles["BodyText"],
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#444444"),
    )
)
styles.add(
    ParagraphStyle(
        name="Caption",
        parent=styles["BodyText"],
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#555555"),
        alignment=TA_CENTER,
        spaceBefore=2,
        spaceAfter=14,
    )
)
styles.add(
    ParagraphStyle(
        name="TitleBig",
        parent=styles["Title"],
        fontSize=22,
        leading=26,
        textColor=colors.HexColor("#16324a"),
    )
)
styles.add(
    ParagraphStyle(
        name="CodeFile", parent=styles["Code"], fontSize=7.3, leading=8.8, fontName="Courier"
    )
)

code_bg = colors.HexColor("#f4f6f8")


def code_block(text: str, font_size: float = 8.0, leading: float = 9.6, boxed: bool = True):
    """Renders a code listing. `boxed=True` wraps it in a shaded single-cell
    table (nice for short excerpts guaranteed to fit on one page). Long
    listings (e.g. full-file appendix dumps) must use boxed=False: a
    single-cell Table cannot split across a page break in reportlab, so a
    file longer than one page would raise a LayoutError.
    """
    pre = Preformatted(
        text,
        ParagraphStyle(
            name="cb",
            fontName="Courier",
            fontSize=font_size,
            leading=leading,
            textColor=colors.HexColor("#1a1a1a"),
        ),
    )
    if not boxed:
        return pre
    t = Table([[pre]], colWidths=[6.4 * inch])
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), code_bg),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#d0d5db")),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return t


def para(text: str, style="Bodyc"):
    return Paragraph(text, styles[style])


def h1(text):
    return Paragraph(text, styles["H1c"])


def h2(text):
    return Paragraph(text, styles["H2c"])


def h3(text):
    return Paragraph(text, styles["H3c"])


cell_style = ParagraphStyle(
    name="cell",
    fontName="Helvetica",
    fontSize=8.3,
    leading=10.5,
    textColor=colors.HexColor("#1a1a1a"),
)
cell_style_bold = ParagraphStyle(name="cellb", parent=cell_style, fontName="Helvetica-Bold")
cell_style_mono = ParagraphStyle(name="cellm", parent=cell_style, fontName="Courier", fontSize=7.8)
header_style = ParagraphStyle(
    name="cellh", parent=cell_style, fontName="Helvetica-Bold", textColor=colors.white
)


def cell(text, mono=False, bold=False, header=False):
    """Wrap plain text as a Paragraph so it word-wraps inside its column
    width. Plain strings placed directly in reportlab Table cells do NOT
    reliably respect colWidths and can visually overflow into neighboring
    columns (observed in an early draft of this report), so every
    non-trivial table cell in this script goes through this helper.
    """
    text = str(text).replace("\n", "<br/>")
    style = (
        header_style
        if header
        else (cell_style_mono if mono else (cell_style_bold if bold else cell_style))
    )
    return Paragraph(text, style)


def table_rows(rows, mono_cols=()):
    """Convert a list-of-lists of plain strings into Paragraph cells,
    with the header row bolded/white and given `mono_cols` column indices
    rendered in a monospace font."""
    out = []
    for r_idx, row in enumerate(rows):
        out.append(
            [
                cell(v, header=(r_idx == 0), mono=(r_idx > 0 and c_idx in mono_cols))
                for c_idx, v in enumerate(row)
            ]
        )
    return out


def img(path, width=6.3 * inch, caption=None):
    im = Image(path)
    ratio = im.imageHeight / im.imageWidth
    im.drawWidth = width
    im.drawHeight = width * ratio
    max_h = 8.8 * inch
    if im.drawHeight > max_h:
        im.drawHeight = max_h
        im.drawWidth = max_h / ratio
    elems = [im]
    if caption:
        elems.append(Paragraph(caption, styles["Caption"]))
    return elems


story = []

# ---------------------------------------------------------------- TITLE PAGE
story.append(Spacer(1, 1.0 * inch))
story.append(
    Paragraph("AIMLCZG546 — Software Engineering for Machine Learning", styles["TitleBig"])
)
story.append(Spacer(1, 0.15 * inch))
story.append(
    Paragraph(
        "Assignment II — Healthcare: Heart Disease Prediction System",
        ParagraphStyle(
            name="sub",
            parent=styles["Heading2"],
            alignment=TA_CENTER,
            textColor=colors.HexColor("#444"),
        ),
    )
)
story.append(
    Paragraph(
        "Implementation, Code Quality & Testing / QA",
        ParagraphStyle(
            name="sub2",
            parent=styles["Heading3"],
            alignment=TA_CENTER,
            textColor=colors.HexColor("#666"),
        ),
    )
)
story.append(Spacer(1, 0.5 * inch))

group_data = [
    ["Sl. No", "BITS ID", "Name", "Assignment II Contribution", "%"],
    [
        "1",
        "2024ac05041",
        "Sampath Shetty",
        "Objectives 1.1 & 1.2: package/module design (OOP), research-vs-production code comparison; report compilation",
        "25%",
    ],
    [
        "2",
        "2024ac05777",
        "Balasubramani T",
        "Objectives 1.3 & 1.4: error handling/logging design, black/flake8/isort setup and before/after lint report",
        "25%",
    ],
    [
        "3",
        "2024ac05827",
        "Ankit Thanvi",
        "Objective 1.5 & 2.9: FastAPI REST design (endpoints, schemas, status codes), production testing strategy & security write-up",
        "25%",
    ],
    [
        "4",
        "2024ad05344",
        "Anish Radhakrishnan Shobha Kaithassery",
        "Objectives 2.6, 2.7 & 2.8: pytest suite (unit/integration/data-validation/ML-specific tests), model & data quality metrics",
        "25%",
    ],
]
gt = Table(
    table_rows(group_data), colWidths=[0.4 * inch, 0.85 * inch, 1.15 * inch, 3.6 * inch, 0.4 * inch]
)
gt.setStyle(
    TableStyle(
        [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1d4e73")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#c7ccd1")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f5f8")]),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]
    )
)
story.append(gt)
story.append(Spacer(1, 0.35 * inch))
story.append(
    Paragraph(
        "Every member contributed equally (25%) across requirements gathering, implementation, testing, and "
        "report writing; the table above lists each member's primary lead area for Assignment II. Group and "
        "member composition carried over unchanged from Assignment I (Group 112).",
        styles["Small"],
    )
)
story.append(PageBreak())

# ---------------------------------------------------------------- INTRO
story.append(h1("Recap: The System (from Assignment I)"))
story.append(
    para(
        "Assignment I defined a <b>Heart Disease Prediction System</b>: a binary classifier that ingests 13 "
        "clinical features (age, cholesterol, resting blood pressure, ECG results, etc.) from the UCI Heart "
        "Disease dataset and predicts disease presence, using a scikit-learn <b>Pipeline Pattern</b> "
        "(preprocessing + Random Forest classifier) and a <b>Repository Pattern</b> (DataRepository, "
        "ModelRepository, PredictionRepository) for I/O abstraction. Assignment II takes this research "
        "notebook and re-implements it as a tested, documented, deployable production system, while keeping "
        "the same architectural patterns and clinical domain."
    )
)
story.append(
    para(
        "All work for this assignment lives in a self-contained Python package, "
        "<font face='Courier'>heart_disease_system/</font>, submitted alongside this report:"
    )
)
story.append(
    code_block(
        "heart_disease_system/\n"
        "  src/heart_disease/     # production package (importable, tested)\n"
        "    config.py            # centralized Settings dataclass\n"
        "    exceptions.py        # domain exception hierarchy\n"
        "    logging_config.py    # structured logging setup\n"
        "    repositories.py      # Data / Model / Prediction repositories\n"
        "    feature_engineering.py  # ColumnTransformer (Pipeline Pattern)\n"
        "    model_training.py    # ModelTrainer class\n"
        "    inference.py         # InferenceService class\n"
        "    data_quality.py      # schema validation + drift detection (PSI)\n"
        "    metrics.py           # model quality metric suite\n"
        "    schemas.py           # Pydantic request/response models\n"
        "  api/main.py            # FastAPI REST application\n"
        "  tests/                 # 35 pytest tests (unit/integration/data/ML)\n"
        "  scripts/train.py       # CLI: train + persist model\n"
        "  scripts/quality_report.py  # CLI: data + model quality report\n"
        "  pyproject.toml, setup.cfg, requirements.txt",
        font_size=7.6,
        leading=9.6,
    )
)
story.append(Spacer(1, 0.1 * inch))
story.extend(
    img(
        os.path.join(SCR, "00_architecture.png"),
        caption="Figure 1. Production system architecture — request-time inference path (top) and offline training path (middle), sitting on shared cross-cutting modules for data quality, model quality, and logging/config (bottom).",
    )
)

story.append(PageBreak())

# ---------------------------------------------------------------- OBJECTIVE 1.1
story.append(h1("Objective 1 — Implementation and Code Sharing"))
story.append(h2("1.1 OOP / Modular Refactor of the ML Application"))
story.append(
    para(
        "The Assignment I notebook mixed data loading, preprocessing, training, evaluation, and inference in "
        "one linear sequence of cells sharing global variables (<font face='Courier'>df</font>, "
        "<font face='Courier'>X_train</font>, <font face='Courier'>heart_disease_pipeline</font>, ...). For "
        "Assignment II this was decomposed into single-responsibility classes, each independently importable "
        "and testable:"
    )
)
resp_data = [
    ["Class / Module", "Responsibility"],
    ["DataRepository", "Loads and returns the clinical dataset (abstracts the data source)"],
    [
        "FeatureEngineer",
        "Builds the preprocessing ColumnTransformer (impute, scale, one-hot encode)",
    ],
    ["ModelTrainer", "Builds the sklearn Pipeline, runs stratified CV, fits, and validates inputs"],
    ["ModelRepository", "Persists / loads the trained pipeline artifact (.pkl)"],
    [
        "InferenceService",
        "Validates input, loads the model, predicts, computes risk tier, logs the call",
    ],
    ["PredictionRepository", "Appends every prediction to an audit log; exports to JSON"],
    ["data_quality module", "Schema/range validation and PSI-based drift detection functions"],
    ["metrics module", "Computes the model-quality metric suite (accuracy, F1, ROC-AUC, Brier)"],
]
rt = Table(table_rows(resp_data, mono_cols={0}), colWidths=[1.7 * inch, 4.7 * inch])
rt.setStyle(
    TableStyle(
        [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1d4e73")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#c7ccd1")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f5f8")]),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]
    )
)
story.append(rt)
story.append(Spacer(1, 0.12 * inch))
story.append(
    para(
        "This preserves both patterns selected in Assignment I's architecture (Pipeline Pattern in "
        "<font face='Courier'>feature_engineering.py</font> + <font face='Courier'>model_training.py</font>; "
        "Repository Pattern in <font face='Courier'>repositories.py</font>) while adding dependency "
        "injection (each class accepts its collaborators as constructor arguments, defaulting to a real "
        "implementation) so tests can substitute temp-directory repositories or in-memory fakes."
    )
)
story.append(h3("Example — FeatureEngineer (functional composition inside a class)"))
story.append(code_block("""class FeatureEngineer:
    def __init__(self, numerical_features=None, categorical_features=None):
        self.numerical_features = list(numerical_features or settings.numerical_features)
        self.categorical_features = list(categorical_features or settings.categorical_features)

    def build_preprocessor(self) -> ColumnTransformer:
        numerical_pipeline = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        categorical_pipeline = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        return ColumnTransformer(transformers=[
            ("num", numerical_pipeline, self.numerical_features),
            ("cat", categorical_pipeline, self.categorical_features),
        ])"""))

story.append(PageBreak())

# ---------------------------------------------------------------- OBJECTIVE 1.2
story.append(h2("1.2 Research Code vs. Production Code"))
story.append(
    para(
        "The Assignment I notebook (<font face='Courier'>SE4ML_Assignment/Group112_v1.ipynb</font>) is kept "
        "unchanged as the <b>research prototype</b> and is submitted alongside this report at "
        "<font face='Courier'>docs/research_notebook/Group112_v1.ipynb</font> in the code bundle; it is not "
        "modified. It is contrasted below against the <b>production package</b> built for Assignment II, "
        "using the inference/model-training component as the concrete example requested by the brief."
    )
)
comp_data = [
    ["Aspect", "Research code (Assignment I notebook)", "Production code (Assignment II package)"],
    [
        "Structure",
        "Linear notebook cells (Sections A-J), shared\nglobal variables (df, X_train, pipeline)",
        "heart_disease package: FeatureEngineer,\nModelTrainer, InferenceService classes",
    ],
    [
        "Status reporting",
        "print() statements only",
        "Python logging module, INFO/WARNING/ERROR,\ntimestamps, routable to files/monitoring",
    ],
    [
        "Error handling",
        "None — a bad input raises a raw\nKeyError/ValueError deep in sklearn",
        "Custom exceptions (DataValidationError,\nModelNotFoundError, ...) mapped to HTTP codes",
    ],
    [
        "Reuse / imports",
        "Cannot be imported; must re-run cells",
        "pip-installable package, imported by the\nAPI, CLI scripts, and 35 pytest tests",
    ],
    ["Testing", "None", "35 automated tests, 90% line coverage"],
    ["Config", "Magic numbers inline in cells", "Single frozen Settings dataclass"],
    ["Interface", "None (notebook only)", "REST API (FastAPI) + CLI scripts"],
]
ct = Table(table_rows(comp_data), colWidths=[1.0 * inch, 2.55 * inch, 2.85 * inch])
ct.setStyle(
    TableStyle(
        [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1d4e73")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#c7ccd1")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f5f8")]),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]
    )
)
story.append(ct)
story.append(Spacer(1, 0.14 * inch))

story.append(h3("Verbatim excerpt — Assignment I notebook, Section B (research code)"))
story.append(
    para(
        "Reproduced unmodified from <font face='Courier'>Group112_v1.ipynb</font> for direct comparison "
        "against the production <font face='Courier'>DataRepository</font> in "
        "<font face='Courier'>repositories.py</font> (Objective 1.1): no type hints, no logging module, "
        "no error handling, only <font face='Courier'>print()</font> for status — the class this "
        "assignment's production version was built from."
    )
)
story.append(
    code_block(
        '''class DataRepository:
    """
    Repository Pattern: Abstracts all data access operations.
    The ML pipeline never reads raw files directly — it uses this repository.
    """

    def load_heart_disease_data(self):
        """
        Loads the UCI Heart Disease dataset.
        Uses a synthetic equivalent if internet is unavailable.
        Returns a clean DataFrame.
        """
        columns = [
            'age', 'sex', 'cp', 'trestbps', 'chol',
            'fbs', 'restecg', 'thalach', 'exang',
            'oldpeak', 'slope', 'ca', 'thal', 'target'
        ]
        np.random.seed(42)
        n = 303
        data = pd.DataFrame({ ... })   # feature columns built inline here
        ...
        print(f" DataRepository: Dataset loaded — {data.shape[0]} records, {data.shape[1]} features")
        print(f"   Target distribution: {dict(data['target'].value_counts())}")
        return data''',
        font_size=7.6,
        leading=9.4,
    )
)

story.append(PageBreak())

# ---------------------------------------------------------------- OBJECTIVE 1.3
story.append(h2("1.3 Error Handling and Logging"))
story.append(
    para(
        "Structured logging (Python's <font face='Courier'>logging</font> module, configured once in "
        "<font face='Courier'>logging_config.py</font> with timestamps and levels) plus explicit error "
        "handling with a custom exception hierarchy (<font face='Courier'>exceptions.py</font>) was added to "
        "more than three critical functions. The three most significant are:"
    )
)
story.append(
    ListFlowable(
        [
            ListItem(
                Paragraph(
                    "<b>DataRepository.load_heart_disease_data()</b> — INFO on successful load with shape/target "
                    "balance; WARNING if the loaded data contains nulls; ERROR (re-raised) on any I/O failure.",
                    styles["Bodyc"],
                )
            ),
            ListItem(
                Paragraph(
                    "<b>ModelTrainer.train()</b> — ERROR + <font face='Courier'>ModelTrainingError</font> on empty data "
                    "or a single-class target; WARNING on severe class imbalance or sub-chance CV score; INFO on "
                    "successful cross-validation and fit.",
                    styles["Bodyc"],
                )
            ),
            ListItem(
                Paragraph(
                    "<b>InferenceService.predict()</b> — ERROR + <font face='Courier'>DataValidationError</font> on bad "
                    "input; ERROR + <font face='Courier'>ModelNotFoundError</font> if no model is on disk (kept distinct "
                    "from generic inference failure so the API can return 503 vs 500); WARNING on borderline "
                    "(40-60%) risk scores; INFO at request start and completion.",
                    styles["Bodyc"],
                )
            ),
        ],
        bulletType="bullet",
    )
)
story.append(h3("Example — InferenceService.predict() (excerpt)"))
story.append(code_block("""def predict(self, patient_id: str, patient_data: dict) -> dict:
    logger.info("Inference requested for patient_id=%s", patient_id)
    try:
        self._validate_patient_data(patient_data)
    except DataValidationError as exc:
        logger.error("Input validation failed for patient_id=%s: %s", patient_id, exc)
        raise

    try:                       # missing-model is a distinct failure mode (-> HTTP 503)
        model = self._get_model()
    except ModelNotFoundError as exc:
        logger.error("No trained model available for patient_id=%s: %s", patient_id, exc)
        raise

    try:                       # unexpected inference failure (-> HTTP 500)
        patient_df = pd.DataFrame([patient_data])
        prediction = model.predict(patient_df)[0]
        probability = model.predict_proba(patient_df)[0, 1]
    except Exception as exc:
        logger.error("Inference failed for patient_id=%s: %s", patient_id, exc)
        raise InferenceError(f"Inference failed: {exc}") from exc

    risk_percent = probability * 100
    if 40 <= risk_percent <= 60:
        logger.warning("Borderline risk score for patient_id=%s: %.2f%%", patient_id, risk_percent)
    ..."""))

story.append(Spacer(1, 0.1 * inch))
story.append(
    para(
        "<font face='Courier'>scripts/logging_demo.py</font> deliberately drives every level through four "
        "modules in one run: a clean load (INFO) then an injected null value (WARNING) in "
        "<font face='Courier'>heart_disease.repositories</font> / <font face='Courier'>data_quality</font>; "
        "a normal fit (INFO) then a synthetically imbalanced target (WARNING) in "
        "<font face='Courier'>heart_disease.model_training</font>; a model save and reload (INFO, INFO) in "
        "<font face='Courier'>heart_disease.repositories</font>; and a valid prediction (INFO, INFO), an "
        "out-of-range input (ERROR), and a missing-model call (ERROR) in "
        "<font face='Courier'>heart_disease.inference</font>. The real console output:"
    )
)
story.extend(
    img(
        os.path.join(SCR, "06_logging_demo.png"),
        caption="Figure 2. scripts/logging_demo.py console output — INFO, WARNING, and ERROR all firing from 4 different modules (repositories, data_quality, model_training, inference) in a single run, including a model save immediately followed by a successful reload.",
    )
)

story.append(PageBreak())

# ---------------------------------------------------------------- OBJECTIVE 1.4
story.append(h2("1.4 Code Formatting and Linting"))
story.append(
    para(
        "<font face='Courier'>black</font> (formatting), <font face='Courier'>isort</font> (import ordering), "
        "and <font face='Courier'>flake8</font> (style/unused-import linting) were applied to the entire "
        "package (22 files across <font face='Courier'>src/</font>, <font face='Courier'>api/</font>, "
        "<font face='Courier'>tests/</font>, <font face='Courier'>scripts/</font>), configured via "
        "<font face='Courier'>pyproject.toml</font> (black/isort, 100-char line length, black profile) and "
        "<font face='Courier'>setup.cfg</font> (flake8). Before running the formatters, the freshly written "
        "codebase had 13 files needing reformatting, 1 import-order issue, 2 unused imports, and 14 "
        "line-too-long violations. Running <font face='Courier'>black</font> + <font face='Courier'>isort</font> "
        "and removing the two unused imports brought the codebase to zero lint issues, confirmed by re-running "
        "all three tools with <font face='Courier'>--check</font>."
    )
)
story.extend(
    img(
        os.path.join(SCR, "02_lint_before.png"),
        caption="Figure 3. BEFORE — black/isort/flake8 flag 13 unformatted files, 1 import-order issue, and 16 style violations (2 unused imports + 14 long lines).",
    )
)
story.extend(
    img(
        os.path.join(SCR, "03_lint_after.png"),
        caption="Figure 4. AFTER — black, isort, and flake8 all report zero issues across the 22-file package.",
    )
)

story.append(PageBreak())

# ---------------------------------------------------------------- OBJECTIVE 1.5
story.append(h2("1.5 REST API Design (FastAPI)"))
story.append(
    para(
        "<font face='Courier'>api/main.py</font> exposes the inference service over HTTP. API design choices "
        "follow standard REST practice: clear, resource-oriented endpoints; explicit Pydantic request/response "
        "schemas (<font face='Courier'>schemas.py</font>) that validate every field's type and clinically "
        "plausible range before it reaches the model; and a distinct HTTP status code per failure mode via "
        "global exception handlers, rather than collapsing every error to 500."
    )
)
ep_data = [
    ["Method & Path", "Purpose", "Success", "Failure modes"],
    ["GET /health", "Liveness/readiness probe", "200", "-"],
    [
        "POST /predict",
        "Run inference for one patient",
        "200",
        "422 (bad input), 503 (no model), 500 (unexpected)",
    ],
    ["GET /predictions", "Read the prediction audit log", "200", "-"],
]
et = Table(
    table_rows(ep_data, mono_cols={0}), colWidths=[1.3 * inch, 1.75 * inch, 0.75 * inch, 2.6 * inch]
)
et.setStyle(
    TableStyle(
        [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1d4e73")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#c7ccd1")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f5f8")]),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]
    )
)
story.append(et)
story.append(Spacer(1, 0.12 * inch))
story.append(para("<b>Request/response contract</b> (excerpt, full definitions in schemas.py):"))
story.append(code_block("""class PatientFeatures(BaseModel):
    age: int = Field(..., ge=0, le=120)
    trestbps: int = Field(..., ge=60, le=260)   # ... all 13 fields range-checked
    oldpeak: float = Field(..., ge=0.0, le=10.0)

class PredictionRequest(BaseModel):
    patient_id: str = Field(..., min_length=1, max_length=64)
    features: PatientFeatures

class PredictionResponse(BaseModel):
    patient_id: str
    prediction: str            # "DISEASE PRESENT" | "NO DISEASE"
    probability: float
    risk_score_pct: float
    risk_tier: str              # "LOW" | "MODERATE" | "HIGH"
    recommendation: str"""))
story.append(Spacer(1, 0.1 * inch))
story.append(
    para(
        "The API was started locally (<font face='Courier'>uvicorn main:app</font>) and exercised end-to-end with curl:"
    )
)
story.extend(
    img(
        os.path.join(SCR, "05_api_demo.png"),
        caption="Figure 5. Live API demo: health check, a high-risk and a low-risk prediction, a 422 validation failure, and the prediction audit log.",
    )
)

story.append(PageBreak())

# ---------------------------------------------------------------- OBJECTIVE 2
story.append(h1("Objective 2 — Quality Assurance"))
story.append(h2("2.6 Test Types Implemented"))
story.append(
    para(
        "35 automated tests were written with <font face='Courier'>pytest</font>, covering four distinct test "
        "types (more than the minimum two requested):"
    )
)
story.append(
    ListFlowable(
        [
            ListItem(
                Paragraph(
                    "<b>Unit tests</b> — <font face='Courier'>test_feature_engineering.py</font>, "
                    "<font face='Courier'>test_repositories.py</font>, <font face='Courier'>test_metrics.py</font>: "
                    "isolated checks of the preprocessing pipeline and repository save/load round-trips.",
                    styles["Bodyc"],
                )
            ),
            ListItem(
                Paragraph(
                    "<b>Data validation tests</b> — <font face='Courier'>test_data_validation.py</font>: schema/"
                    "missing-value/range checks and PSI drift-detection sanity checks.",
                    styles["Bodyc"],
                )
            ),
            ListItem(
                Paragraph(
                    "<b>Integration tests</b> — <font face='Courier'>test_api_integration.py</font>: exercises the "
                    "full FastAPI app through Starlette's TestClient (routing, Pydantic validation, exception "
                    "handlers, and the real inference service together).",
                    styles["Bodyc"],
                )
            ),
            ListItem(
                Paragraph(
                    "<b>ML-specific tests</b> — <font face='Courier'>test_model_training.py</font> and "
                    "<font face='Courier'>test_inference.py</font> (Objective 2.7, detailed below).",
                    styles["Bodyc"],
                )
            ),
        ],
        bulletType="bullet",
    )
)
story.extend(
    img(
        os.path.join(SCR, "01_pytest_run.png"),
        caption="Figure 6. Full pytest run: 35/35 tests passing with 90% statement coverage on the heart_disease package.",
    )
)

story.append(PageBreak())

story.append(h2("2.7 ML-Specific Tests"))
story.append(h3("(a) Model training tests"))
story.append(
    ListFlowable(
        [
            ListItem(
                Paragraph(
                    "<b>Overfit-on-a-small-batch</b> — trains on a 20-row sample and asserts training accuracy "
                    ">= 0.95, verifying the training loop is wired correctly (features/labels aligned, "
                    "preprocessor actually fit).",
                    styles["Bodyc"],
                )
            ),
            ListItem(
                Paragraph(
                    "<b>Loss decreases</b> — trains a GradientBoostingClassifier and asserts its per-stage "
                    "<font face='Courier'>train_score_</font> trends downward across boosting stages "
                    "(mean of first 5 stages > mean of last 5).",
                    styles["Bodyc"],
                )
            ),
            ListItem(
                Paragraph(
                    "Plus negative tests: training on empty data or a single-class target raises "
                    "<font face='Courier'>ModelTrainingError</font>; saving before training raises the same.",
                    styles["Bodyc"],
                )
            ),
        ],
        bulletType="bullet",
    )
)
story.append(h3("(b) Inference tests"))
story.append(
    ListFlowable(
        [
            ListItem(
                Paragraph(
                    "<b>Output shape/range</b> — prediction label in {0,1}, probability in [0,1], risk tier in "
                    "{LOW, MODERATE, HIGH}.",
                    styles["Bodyc"],
                )
            ),
            ListItem(
                Paragraph(
                    "<b>Invariance test</b> — changing only <font face='Courier'>patient_id</font> (a field with no "
                    "clinical signal) does not change the prediction or probability.",
                    styles["Bodyc"],
                )
            ),
            ListItem(
                Paragraph(
                    "<b>Directional test</b> — increasing <font face='Courier'>oldpeak</font> (ST depression, a "
                    "known risk factor) from 0.0 to 6.0 while holding all other features fixed does not "
                    "decrease predicted risk.",
                    styles["Bodyc"],
                )
            ),
            ListItem(
                Paragraph(
                    "Plus negative tests: missing or out-of-range features raise "
                    "<font face='Courier'>DataValidationError</font>; predicting with no saved model raises "
                    "<font face='Courier'>ModelNotFoundError</font>.",
                    styles["Bodyc"],
                )
            ),
        ],
        bulletType="bullet",
    )
)
story.append(h3("Example — directional test"))
story.append(
    code_block(
        """def test_directional_risk_increases_with_oldpeak(inference_service, sample_patient):
    low = {**sample_patient, "oldpeak": 0.0, "age": 35, "cp": 0, "thalach": 190, "ca": 0}
    high = {**low, "oldpeak": 6.0}     # only oldpeak changes

    low_result = inference_service.predict("PT-LOW", low)
    high_result = inference_service.predict("PT-HIGH", high)

    assert high_result["probability"] >= low_result["probability"]"""
    )
)

story.append(PageBreak())

# ---------------------------------------------------------------- 2.8
story.append(h2("2.8 Model & Data Quality Metrics"))
story.append(h3("(a) Model quality metrics (metrics.py)"))
story.append(
    para(
        "Beyond accuracy, <font face='Courier'>evaluate_model_quality()</font> reports <b>ROC-AUC</b> and "
        "<b>Recall</b> (Assignment I's Goals G1/G2), plus <b>F1</b>, <b>Precision</b>, and the "
        "<b>Brier score</b> as a calibration metric — important for a clinical risk score where the "
        "probability itself (not just the 0/1 label) is shown to the clinician."
    )
)
story.append(h3("(b) Data quality metrics (data_quality.py)"))
story.append(
    para(
        "<font face='Courier'>validate_schema()</font> reports (1) <b>completeness</b> — % missing values, and "
        "(2) <b>schema/range validity</b> — required columns present and every value within clinically "
        "plausible bounds. <font face='Courier'>population_stability_index()</font> adds a third check: "
        "<b>distribution drift</b> between a reference and current dataset (PSI &lt; 0.1 = no drift, "
        "0.1-0.25 = monitor, &gt; 0.25 = significant drift)."
    )
)
story.append(
    para(
        "These were run together as a combined report against the held-out test set, and against a simulated 'production batch' with a synthetic +15-year age shift and 20% cholesterol inflation to demonstrate drift detection actually firing:"
    )
)
story.extend(
    img(
        os.path.join(SCR, "04_quality_report.png"),
        caption="Figure 7. Data quality (schema check + PSI drift — age correctly flagged as SIGNIFICANT DRIFT, cholesterol as MONITOR) and model quality (ROC-AUC 0.977, Recall 0.979, Brier 0.078) on the held-out test set. Both Assignment I goals (G1: ROC-AUC>=0.90, G2: Recall>=0.88) are met.",
    )
)

story.append(PageBreak())

# ---------------------------------------------------------------- 2.9
story.append(h2("2.9 Production Testing & Security"))
story.append(h3("Testing/experimentation approach for production"))
story.append(
    para(
        "Before a retrained model fully replaces the current one in this clinical setting, a "
        "<b>shadow deployment</b> is the safest rollout strategy: the new model runs alongside the "
        "production model on every incoming request, its predictions are logged (via "
        "<font face='Courier'>PredictionRepository</font>, already audit-logging every call) but never shown "
        "to the clinician or used for the recommendation. After enough volume accumulates, offline metrics "
        "(ROC-AUC, Recall, Brier score, and PSI drift versus the training reference — all already implemented "
        "in <font face='Courier'>metrics.py</font> / <font face='Courier'>data_quality.py</font>) are compared "
        "between champion and challenger. Only if the challenger meets or exceeds Goals G1/G2 without "
        "degrading recall on any demographic subgroup does it proceed to a <b>canary release</b> (e.g. 5% of "
        "live traffic for a defined window, with automatic rollback if recall or ROC-AUC regresses), before a "
        "full rollout. This avoids ever exposing patients to an unvalidated model's live recommendation, which "
        "matters more here than in a typical A/B test given the clinical decision-support use case."
    )
)
story.append(h3("Security consideration"))
story.append(
    para(
        "<b>Input validation to prevent malformed/adversarial inputs</b> is the primary control implemented: "
        "every field in <font face='Courier'>PatientFeatures</font> is Pydantic-typed and range-constrained "
        "(e.g. <font face='Courier'>age: int = Field(ge=0, le=120)</font>), so out-of-range, wrong-type, or "
        "missing values are rejected with HTTP 422 before ever reaching the model or being logged — this both "
        "prevents crashes/undefined behaviour from garbage input and narrows the attack surface for "
        "adversarially crafted feature vectors designed to force a specific risk tier. A related concern not "
        "yet implemented but worth flagging for a real deployment is <b>model/data access control</b>: the "
        "current API has no authentication, so any caller can query <font face='Courier'>/predict</font> or "
        "read the <font face='Courier'>/predictions</font> audit log, which would need to sit behind clinician "
        "authentication and role-based access before handling real patient data (HIPAA requirement noted in "
        "Assignment I's Business View)."
    )
)

story.append(PageBreak())

# ---------------------------------------------------------------- SUMMARY
story.append(h1("Summary"))
summary_data = [
    ["Requirement", "Status"],
    ["1.1 OOP/modular refactor (data, features, training, inference as classes)", "Done"],
    ["1.2 Research vs. production code comparison", "Done"],
    ["1.3 Error handling + logging (>=3 critical functions, 3 log levels)", "Done"],
    ["1.4 Formatting/linting with before/after evidence (black, flake8, isort)", "Done"],
    ["1.5 REST API (FastAPI) with clear endpoints, schemas, status codes", "Done"],
    [
        "2.6 >=2 test types (unit, data-validation, integration, ML-specific)",
        "Done — 4 types, 35 tests",
    ],
    [
        "2.7 ML-specific tests (training: overfit/loss; inference: shape/invariance/directional)",
        "Done",
    ],
    ["2.8 >=2 model quality metrics + >=2 data quality metrics", "Done — 6 model, 3 data metrics"],
    ["2.9 Production testing approach + security consideration", "Done"],
]
status_style = ParagraphStyle(
    name="statusok",
    parent=cell_style,
    textColor=colors.HexColor("#1a7a3c"),
    fontName="Helvetica-Bold",
)
summary_rows = [table_rows([summary_data[0]])[0]] + [
    [cell(req), Paragraph(status, status_style)] for req, status in summary_data[1:]
]
st = Table(summary_rows, colWidths=[4.6 * inch, 1.7 * inch])
st.setStyle(
    TableStyle(
        [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1d4e73")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#c7ccd1")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f5f8")]),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]
    )
)
story.append(st)
story.append(Spacer(1, 0.2 * inch))
story.append(
    para(
        "Final held-out test-set model performance: Accuracy 0.902, Precision 0.902, Recall 0.979, F1 0.939, "
        "ROC-AUC 0.977, Brier score 0.078. Goal G1 (ROC-AUC >= 0.90) and Goal G2 (Recall >= 0.88) are both met. "
        "Test suite: 35/35 passing, 90% statement coverage. Lint: 0 issues (black, isort, flake8) across 22 files."
    )
)

story.append(PageBreak())

# ---------------------------------------------------------------- APPENDIX: FULL CODE
story.append(h1("Appendix — Full Source Code"))
story.append(para("Complete listing of the production package submitted with this report."))

code_files = [
    "src/heart_disease/__init__.py",
    "src/heart_disease/config.py",
    "src/heart_disease/exceptions.py",
    "src/heart_disease/logging_config.py",
    "src/heart_disease/repositories.py",
    "src/heart_disease/feature_engineering.py",
    "src/heart_disease/data_quality.py",
    "src/heart_disease/metrics.py",
    "src/heart_disease/model_training.py",
    "src/heart_disease/inference.py",
    "src/heart_disease/schemas.py",
    "api/main.py",
    "scripts/train.py",
    "scripts/quality_report.py",
    "scripts/logging_demo.py",
    "tests/conftest.py",
    "tests/test_data_validation.py",
    "tests/test_feature_engineering.py",
    "tests/test_repositories.py",
    "tests/test_model_training.py",
    "tests/test_inference.py",
    "tests/test_metrics.py",
    "tests/test_api_integration.py",
]

for rel_path in code_files:
    abs_path = os.path.join(ROOT, rel_path)
    with open(abs_path) as f:
        content = f.read()
    story.append(
        Paragraph(
            rel_path,
            ParagraphStyle(
                name="fname",
                parent=styles["Heading4"],
                textColor=colors.HexColor("#1d4e73"),
                spaceBefore=10,
                spaceAfter=4,
            ),
        )
    )
    story.append(code_block(content, font_size=6.6, leading=8.0, boxed=False))
    story.append(Spacer(1, 0.14 * inch))

doc = SimpleDocTemplate(
    OUT_PATH,
    pagesize=LETTER,
    leftMargin=0.65 * inch,
    rightMargin=0.65 * inch,
    topMargin=0.6 * inch,
    bottomMargin=0.6 * inch,
    title="Group112 - Assignment II - Heart Disease Prediction System",
    author="Group 112",
)
doc.build(story)
print(f"Built {OUT_PATH}")

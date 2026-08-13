"""Renders the Assignment II production architecture diagram to PNG."""

from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

W, H = 1300, 850
img = Image.new("RGB", (W, H), (250, 250, 252))
draw = ImageDraw.Draw(img)

f_title = ImageFont.truetype(FONT_BOLD, 22)
f_box = ImageFont.truetype(FONT_BOLD, 16)
f_small = ImageFont.truetype(FONT, 13)

draw.text(
    (30, 20),
    "Heart Disease Prediction System — Assignment II Production Architecture",
    font=f_title,
    fill=(20, 24, 33),
)


def box(x, y, w, h, title, lines, color=(235, 242, 250), border=(70, 110, 180)):
    draw.rounded_rectangle([x, y, x + w, y + h], radius=10, fill=color, outline=border, width=2)
    draw.text((x + 14, y + 10), title, font=f_box, fill=(20, 24, 33))
    ty = y + 36
    for line in lines:
        draw.text((x + 14, ty), line, font=f_small, fill=(50, 55, 65))
        ty += 18
    return (x, y, w, h)


def arrow(x1, y1, x2, y2, label=""):
    draw.line([x1, y1, x2, y2], fill=(90, 95, 105), width=2)
    # arrow head
    import math

    ang = math.atan2(y2 - y1, x2 - x1)
    for da in (0.5, -0.5):
        ax = x2 - 10 * math.cos(ang + da)
        ay = y2 - 10 * math.sin(ang + da)
        draw.line([x2, y2, ax, ay], fill=(90, 95, 105), width=2)
    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        draw.text((mx + 6, my - 18), label, font=f_small, fill=(70, 75, 85))


# Client / API layer
b_client = box(
    30,
    80,
    220,
    70,
    "Client",
    ["curl / clinician EHR UI", "sends patient JSON"],
    (250, 240, 220),
    (200, 150, 60),
)
b_api = box(
    300,
    80,
    300,
    110,
    "FastAPI  (api/main.py)",
    [
        "GET  /health",
        "POST /predict",
        "GET  /predictions",
        "Pydantic schemas + exception handlers",
    ],
    (225, 240, 230),
    (60, 150, 100),
)

b_infer = box(
    660,
    80,
    280,
    110,
    "InferenceService",
    [
        "validate -> load model -> predict",
        "risk tier + recommendation",
        "logs INFO/WARNING/ERROR",
    ],
    (235, 230, 250),
    (110, 80, 180),
)

b_predrepo = box(
    1000,
    80,
    270,
    90,
    "PredictionRepository",
    ["audit log of every prediction", "(in-memory + JSON export)"],
    (250, 235, 235),
    (190, 90, 90),
)

arrow(250, 115, 300, 115, "JSON")
arrow(600, 130, 660, 130, "predict()")
arrow(940, 120, 1000, 120, "log()")

# Training / offline layer
b_data = box(
    30,
    260,
    230,
    90,
    "DataRepository",
    ["load_heart_disease_data()", "(UCI Heart Disease schema)"],
    (225, 240, 230),
    (60, 150, 100),
)
b_feat = box(
    300,
    260,
    230,
    90,
    "FeatureEngineer",
    ["ColumnTransformer:", "impute + scale + one-hot"],
    (225, 240, 230),
    (60, 150, 100),
)
b_train = box(
    570,
    260,
    260,
    110,
    "ModelTrainer",
    [
        "Pipeline(preprocessor, classifier)",
        "StratifiedKFold CV, fit()",
        "logs INFO/WARNING/ERROR",
    ],
    (235, 230, 250),
    (110, 80, 180),
)
b_modrepo = box(
    870,
    260,
    260,
    90,
    "ModelRepository",
    ["save() / load() model .pkl", "swap storage backend freely"],
    (250, 235, 235),
    (190, 90, 90),
)

arrow(260, 305, 300, 305)
arrow(530, 305, 570, 305)
arrow(830, 310, 870, 310, "save()")

# InferenceService loads model via ModelRepository too
arrow(1000, 260, 800, 190, "load()")

# Cross-cutting
b_dq = box(
    30,
    400,
    400,
    90,
    "data_quality.py",
    [
        "validate_schema(): missing values, range checks",
        "population_stability_index(): drift detection",
    ],
    (255, 245, 225),
    (200, 150, 60),
)
b_metrics = box(
    460,
    400,
    400,
    90,
    "metrics.py",
    [
        "evaluate_model_quality(): accuracy, precision,",
        "recall, F1, ROC-AUC, Brier score (calibration)",
    ],
    (255, 245, 225),
    (200, 150, 60),
)
b_log = box(
    890,
    400,
    380,
    90,
    "logging_config.py / config.py",
    [
        "structured logging (INFO/WARNING/ERROR)",
        "centralized Settings (thresholds, paths)",
    ],
    (255, 245, 225),
    (200, 150, 60),
)

draw.text(
    (30, 520),
    "Testing (pytest): unit + data-validation + integration (TestClient) + ML-specific (overfit-small-batch,",
    font=f_small,
    fill=(50, 55, 65),
)
draw.text(
    (30, 540),
    "loss-decreases, output shape/range, invariance, directional) — 35 tests, 90% coverage on src/heart_disease.",
    font=f_small,
    fill=(50, 55, 65),
)

draw.rectangle([20, 60, 1280, 590], outline=(210, 213, 220), width=1)

img.save(
    "/sessions/happy-quirky-hamilton/mnt/outputs/heart_disease_system/docs/screenshots/00_architecture.png"
)
print("saved")

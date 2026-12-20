"""Cấu hình dùng chung: đường dẫn, hạt giống ngẫu nhiên, tên cột.

Trong notebook:
    import sys; sys.path.append("..")
    from src.config import *
"""

import os
from pathlib import Path

# Tránh cảnh báo của loky trên Windows 11 (không còn lệnh wmic để đếm nhân CPU)
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(max(1, (os.cpu_count() or 2) - 1)))

# --- Đường dẫn ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_INTERIM = PROJECT_ROOT / "data" / "interim"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# --- Tái lập kết quả ---
RANDOM_STATE = 42
TEST_SIZE = 0.2

# --- Cột trong dữ liệu Global Superstore ---
COL_ORDER_DATE = "Order Date"
COL_SHIP_DATE = "Ship Date"
COL_SALES = "Sales"
COL_PROFIT = "Profit"
COL_QUANTITY = "Quantity"
COL_DISCOUNT = "Discount"
COL_SHIPPING_COST = "Shipping Cost"

CATEGORICAL_COLS = [
    "Category",
    "Sub-Category",
    "Region",
    "Market",
    "Segment",
    "Ship Mode",
    "Order Priority",
]

NUMERIC_COLS = [
    COL_QUANTITY,
    COL_DISCOUNT,
    COL_SHIPPING_COST,
]

# --- Chống rò rỉ dữ liệu: không dùng các cột này khi dự đoán lợi nhuận ---
LEAKAGE_COLS_FOR_PROFIT = [
    COL_SALES,
    COL_PROFIT,
    "Profit Margin",
]

# Thuộc tính đã biết trước khi có kết quả kinh doanh
SAFE_FEATURES = CATEGORICAL_COLS + NUMERIC_COLS

# --- Chỉ số đánh giá dùng thống nhất trong mọi notebook ---
REGRESSION_METRICS = ["R2", "MAE", "RMSE"]


def ensure_dirs() -> None:
    """Tạo các thư mục đầu ra nếu chưa tồn tại."""
    for d in (DATA_INTERIM, DATA_PROCESSED, MODELS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)


def save_figure(fig, name: str, dpi: int = 150) -> Path:
    """Lưu biểu đồ vào reports/figures/<name>.png."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path

from pathlib import Path

# ==========================================================
# 1. ĐƯỜNG DẪN DỰ ÁN & DỮ LIỆU
# ==========================================================
BASE_DIR = Path(__file__).resolve().parent

# Đường dẫn chứa styles.csv và thư mục images\ (sửa nếu bạn di chuyển dữ liệu)
DATA_DIR = Path(r"C:\abcxyz123\btl\NDM\data\archive")
STYLES_CSV = DATA_DIR / "styles.csv"
IMAGES_DIR = DATA_DIR / "images"

# Thư mục lưu đầu ra riêng cho bản Multi-Task (tránh ghi đè artifacts Fashion-MNIST cũ)
ARTIFACTS_DIR = BASE_DIR / "artifacts_multitask"
SPLITS_DIR = ARTIFACTS_DIR / "splits"

TRAIN_SPLIT_CSV = SPLITS_DIR / "train_split.csv"
VAL_SPLIT_CSV = SPLITS_DIR / "val_split.csv"
TEST_SPLIT_CSV = SPLITS_DIR / "test_split.csv"

MODEL_PATH = ARTIFACTS_DIR / "best_multitask_model.pth"
LABEL_MAPS_PATH = ARTIFACTS_DIR / "label_maps.json"
HISTORY_PATH = ARTIFACTS_DIR / "history.json"
CURVES_PATH = ARTIFACTS_DIR / "training_curves.png"
REPORT_PATH = ARTIFACTS_DIR / "classification_report.json"


def get_cm_path(task: str) -> Path:
    """Trả về đường dẫn ảnh Confusion Matrix cho từng nhiệm vụ."""
    return ARTIFACTS_DIR / f"confusion_matrix_{task}.png"


# ==========================================================
# 2. CẤU HÌNH 4 NHIỆM VỤ PHÂN LOẠI (khớp cột styles.csv)
# ==========================================================
TASKS = ["articleType", "baseColour", "gender", "season"]

TASK_DISPLAY_NAMES = {
    "articleType": "Loại trang phục",
    "baseColour": "Màu sắc chủ đạo",
    "gender": "Giới tính / Đối tượng",
    "season": "Mùa phù hợp",
}

# Trọng số đóng góp vào hàm mất mát tổng (ưu tiên articleType vì nhiều lớp và khó nhất)
TASK_WEIGHTS = {
    "articleType": 1.5,
    "baseColour": 1.0,
    "gender": 0.7,
    "season": 0.7,
}

# Ngưỡng tối thiểu số mẫu mỗi lớp để đảm bảo có đủ ảnh cho train / val / test
MIN_SAMPLES_PER_CLASS = {
    "articleType": 20,  # Đủ giữ lại 23 Jackets gốc (và cộng thêm từ dataset_moi)
    "baseColour": 20,
    "gender": 20,
    "season": 20,
}

# Chỉ giữ nhóm sản phẩm chính liên quan đến thời trang (đặt None để lấy tất cả)
ALLOWED_MASTER_CATEGORIES = ["Apparel", "Footwear", "Accessories"]

# ==========================================================
# 3. THÔNG SỐ ẢNH ĐẦU VÀO (RGB chuẩn ImageNet)
# ==========================================================
IMG_SIZE = 128          # Dùng 128 cho cân bằng tốc độ/chất lượng; có thể tăng 224 nếu có GPU
IN_CHANNELS = 3
NORM_MEAN = (0.485, 0.456, 0.406)
NORM_STD = (0.229, 0.224, 0.225)

# ==========================================================
# 4. SIÊU THAM SỐ HUẤN LUYỆN
# ==========================================================
SEED = 42
BACKBONE = "mobilenet_v3_small"  # Hỗ trợ: "mobilenet_v3_small" hoặc "resnet18"
BATCH_SIZE = 64
EPOCHS = 12
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
DROPOUT_RATE = 0.30
LABEL_SMOOTHING = 0.05
FREEZE_BACKBONE = False          # True = đóng băng backbone (train CPU nhanh hơn nhiều)

VAL_RATIO = 0.15
TEST_RATIO = 0.15
EARLY_STOPPING_PATIENCE = 4
NUM_WORKERS = 0                  # An toàn nhất trên Windows + VS Code
# 1. Nới lại trọng số nhánh season (chuẩn hóa ra: Summer ~0.74 | Fall ~0.94 | Winter ~1.14 | Spring ~1.18)
SEASON_CLASS_BALANCE_POWER = 0.3
SEASON_WEIGHT_MULTIPLIERS = {
    "Summer": 0.90,   # Giảm phạt vì 1.320 ảnh Summer đang bị đẩy sang Fall/Winter
    "Fall": 0.95,     # Giảm nhẹ vì đang hút dư từ Summer
    "Winter": 1.05,   # Hạ nhẹ vì đang hút dư từ cả Summer lẫn Fall
    "Spring": 0.50,   # Kìm bớt nhiễu gradient từ lớp quá hiếm (1.5% mẫu)
}

# 2. Bù nhẹ cho nhánh articleType để kéo Recall của Jackets (không đặt 1.0 kẻo tụt Acc tổng)
ARTICLE_CLASS_BALANCE_POWER = 0.25
ARTICLE_WEIGHT_MULTIPLIERS = {
    "Jackets": 1.3,
}

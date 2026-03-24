# ================================================================
# BƯỚC 2: XÂY DỰNG VÀ HUẤN LUYỆN MODEL CNN
# ================================================================
# File: 2_train.py
# Mục tiêu: Xây dựng CNN, huấn luyện, lưu model
#
# CNN (Convolutional Neural Network):
# - Mạng nơ-ron tích chập
# - Hoạt động như "mắt" để nhận diện hình ảnh
# - Trích xuất đặc trưng từ ảnh qua các lớp Convolution
# ================================================================

"""
GIẢI THÍCH KIẾN TRÚC CNN:
==========================

┌─────────────────────────────────────────────────────────────┐
│                    KIẾN TRÚC CNN                             │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ẢNH ĐẦU VÀO                                              │
│  ┌─────────────────────┐                                   │
│  │ 28×28 pixels       │ ← Ảnh xám (1 channel)          │
│  │ ████████████████   │                                   │
│  │ ██          ████  │                                   │
│  │ ██  CHỮ SỐ  ████  │ ← Chữ số viết tay               │
│  │ ██          ████  │                                   │
│  │ ████████████████   │                                   │
│  └─────────────────────┘                                   │
│              │                                              │
│              ▼                                              │
│  ════════════════════════════════════════════════════       │
│                                                             │
│  LỚP 1: CONVOLUTION (Tích chập)                           │
│  ┌─────────────────────────────────────────────────────┐  │
│  │ Conv2D(32, kernel=3×3, activation='relu')           │  │
│  │                                                     │  │
│  │ Hoạt động: Filter 3×3 "trượt" trên ảnh            │  │
│  │             Nhân từng vùng với trọng số            │  │
│  │             Kết quả = Feature Map                   │  │
│  │                                                     │  │
│  │ Ảnh 28×28 ─[32 Filters]─► 28×28×32 Feature Maps │  │
│  └─────────────────────────────────────────────────────┘  │
│              │                                              │
│              ▼                                              │
│  LỚP 2: MAX POOLING (Giá trị lớn nhất)                   │
│  ┌─────────────────────────────────────────────────────┐  │
│  │ MaxPooling2D(pool_size=2×2)                        │  │
│  │                                                     │  │
│  │ Chia ảnh thành blocks 2×2                          │  │
│  │ Lấy giá trị lớn nhất trong mỗi block              │  │
│  │                                                     │  │
│  │ 28×28 ─[2×2 Pool]─► 14×14                        │  │
│  └─────────────────────────────────────────────────────┘  │
│              │                                              │
│              ▼                                              │
│  LỚP 3: CONVOLUTION (Tầng sâu hơn)                        │
│  ┌─────────────────────────────────────────────────────┐  │
│  │ Conv2D(64, kernel=3×3, activation='relu')         │  │
│  │                                                     │  │
│  │ Trích xuất đặc trưng phức tạp hơn                 │  │
│  │ Từ đường thẳng → hình dạng phức tạp               │  │
│  └─────────────────────────────────────────────────────┘  │
│              │                                              │
│              ▼                                              │
│  LỚP 4: MAX POOLING                                      │
│  ┌─────────────────────────────────────────────────────┐  │
│  │ 14×14 ─[2×2 Pool]─► 7×7                            │  │
│  └─────────────────────────────────────────────────────┘  │
│              │                                              │
│              ▼                                              │
│  LỚP 5: FLATTEN (Làm phẳng)                              │
│  ┌─────────────────────────────────────────────────────┐  │
│  │ Chuyển ma trận 2D → Vector 1D                      │  │
│  │                                                     │  │
│  │ 7×7×64 = 3,136 giá trị ──► Vector 3,136 chiều    │  │
│  └─────────────────────────────────────────────────────┘  │
│              │                                              │
│              ▼                                              │
│  LỚP 6: DENSE (Kết nối đầy đủ)                          │
│  ┌─────────────────────────────────────────────────────┐  │
│  │ Dense(10, activation='softmax')                    │  │
│  │                                                     │  │
│  │ Output: Xác suất cho 10 chữ số                     │  │
│  │ [0.01, 0.02, 0.85, 0.05, 0.01, ...]              │  │
│  │  ^        ^       ^        ^                        │  │
│  │  0        1       2        3  ← Số 2 có xác suất  │  │
│  │                      cao nhất (85%)                 │  │
│  └─────────────────────────────────────────────────────┘  │
│                                                             │
└─────────────────────────────────────────────────────────────┘

GIẢI THÍCH CÁC LỚP:
---------------------
1. Conv2D: Bộ lọc trích xuất đặc trưng
2. MaxPooling2D: Giảm kích thước, giữ thông tin quan trọng
3. Flatten: Chuyển ma trận thành vector
4. Dense: Lớp phân loại cuối cùng
"""

# ================================================================
# BƯỚC 2.1: IMPORT THƯ VIỆN
# ================================================================
import numpy as np                  # Load dữ liệu
import tensorflow as tf             # Framework ML
from tensorflow.keras import layers, models  # Xây dựng model
import os                          # Thao tác file

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

print("=" * 60)
print(" BƯỚC 2: XÂY DỰNG VÀ HUẤN LUYỆN MODEL CNN")
print("=" * 60)


# ================================================================
# BƯỚC 2.2: LOAD DỮ LIỆU ĐÃ XỬ LÝ
# ================================================================
print("\n[2.2] Đang load dữ liệu từ file...")

# Load dữ liệu đã xử lý ở Bước 1
data = np.load('mnist_data.npz')
X_train = data['X_train']
Y_train = data['Y_train']
X_test  = data['X_test']
Y_test  = data['Y_test']

print(f"    ✓ Load thành công!")
print(f"      - X_train: {X_train.shape}")
print(f"      - Y_train: {Y_train.shape}")
print(f"      - X_test:  {X_test.shape}")
print(f"      - Y_test:  {Y_test.shape}")


# ================================================================
# BƯỚC 2.3: XÂY DỰNG KIẾN TRÚC CNN
# ================================================================
print("\n[2.3] Đang xây dựng kiến trúc CNN...")

"""
Sequential() là cách đơn giản nhất để xây dựng model
Các lớp được xếp nối tiếp nhau: Input -> Lớp1 -> Lớp2 -> ... -> Output
"""

model = models.Sequential([

    # ====================================
    # BLOCK 1: Trích xuất đặc trưng cơ bản
    # ====================================
    # Conv2D(32, 3x3): 
    #   - 32 bộ lọc (filters)
    #   - Mỗi bộ lọc kích thước 3x3 pixels
    #   - input_shape=(28,28,1): Kích thước ảnh đầu vào
    # activation='relu': 
    #   - Hàm kích hoạt: f(x) = max(0, x)
    #   - Loại bỏ giá trị âm, chỉ giữ giá trị dương
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    
    # MaxPooling2D(2x2):
    #   - Giảm kích thước ảnh
    #   - 28x28 -> 14x14 (giảm 4 lần)
    #   - Lấy giá trị lớn nhất trong mỗi block 2x2
    layers.MaxPooling2D((2, 2)),

    # ====================================
    # BLOCK 2: Trích xuất đặc trưng phức tạp hơn
    # ====================================
    # Conv2D(64, 3x3):
    #   - 64 bộ lọc (nhiều hơn Block 1)
    #   - Trích xuất đặc trưng chi tiết hơn
    layers.Conv2D(64, (3, 3), activation='relu'),
    
    # MaxPooling2D(2x2):
    #   - 14x14 -> 7x7
    layers.MaxPooling2D((2, 2)),

    # ====================================
    # BLOCK 3: Đặc trưng chi tiết nhất
    # ====================================
    # Thêm 1 Conv layer nữa để tăng độ chính xác
    layers.Conv2D(64, (3, 3), activation='relu'),

    # ====================================
    # CLASSIFIER: Phân loại
    # ====================================
    # Flatten():
    #   - Chuyển ma trận 7x7x64 = 3,136 giá trị
    #   - Thành vector 1 chiều (3,136,)
    layers.Flatten(),

    # Dense(10):
    #   - 10 neurons cho 10 chữ số (0-9)
    #   - Mỗi neuron kết nối với tất cả neurons trước đó
    # activation='softmax':
    #   - Chuyển output thành xác suất
    #   - Tổng xác suất = 1.0
    #   - Ví dụ: [0.01, 0.02, 0.85, ...] → Số 2 có xác suất 85%
    layers.Dense(10, activation='softmax')
])

print(f"    ✓ Model đã được xây dựng!")
print(f"      - Tổng tham số: {model.count_params():,}")
print(f"      - Tham số có thể train: {model.count_params():,}")


# ================================================================
# BƯỚC 2.4: HIỂN THỊ KIẾN TRÚC MODEL
# ================================================================
print("\n[2.4] Chi tiết kiến trúc model:")
print("-" * 60)
model.summary()
print("-" * 60)


# ================================================================
# BƯỚC 2.5: COMPILE MODEL
# ================================================================
print("\n[2.5] Đang compile model...")

"""
Compile = Chuẩn bị model để huấn luyện
Cần chỉ định:
- Optimizer: Thuật toán tối ưu
- Loss: Hàm tính sai số
- Metrics: Các chỉ số theo dõi
"""

model.compile(
    optimizer='adam',                  # Adam optimizer - tự động điều chỉnh learning rate
    loss='categorical_crossentropy',   # Hàm mất mát cho phân loại đa lớp
    metrics=['accuracy']               # Theo dõi độ chính xác
)

print(f"    ✓ Compile thành công!")
print(f"      - Optimizer: Adam (learning rate tự động)")
print(f"      - Loss: Categorical Crossentropy")
print(f"      - Metrics: Accuracy")


# ================================================================
# BƯỚC 2.6: HUẤN LUYỆN MODEL
# ================================================================
print("\n[2.6] Đang huấn luyện model...")
print("    (Sẽ mất 5-10 phút tùy máy)")
print("-" * 60)
print(" Epoch |   Loss   | Accuracy | Val Loss | Val Acc")
print("-" * 60)

"""
fit() = Huấn luyện model

Tham số:
- X_train, Y_train: Dữ liệu huấn luyện
- epochs=5: Số lần duyệt qua toàn bộ dữ liệu
- batch_size=32: Số mẫu xử lý trước khi cập nhật trọng số
- validation_data: Dữ liệu kiểm tra (đánh giá sau mỗi epoch)

Epoch và Batch:
- 60,000 ảnh / 32 = 1,875 batches/epoch
- 1 epoch = 1,875 lần cập nhật trọng số
- 5 epochs = 9,375 lần cập nhật
"""

history = model.fit(
    X_train, Y_train,
    epochs=5,
    batch_size=32,
    validation_data=(X_test, Y_test),
    verbose=1
)

print("-" * 60)


# ================================================================
# BƯỚC 2.7: ĐÁNH GIÁ MODEL
# ================================================================
print("\n[2.7] Đánh giá model...")

# Đánh giá trên tập test (10,000 ảnh chưa thấy bao giờ)
test_loss, test_acc = model.evaluate(X_test, Y_test, verbose=0)

print(f"\n    KẾT QUẢ ĐÁNH GIÁ:")
print(f"    ┌{'─'*40}┐")
print(f"    │  Loss:     {test_loss:.4f}                      │")
print(f"    │  Accuracy: {test_acc*100:.2f}%                      │")
print(f"    └{'─'*40}┘")


# ================================================================
# BƯỚC 2.8: LƯU MODEL
# ================================================================
print("\n[2.8] Đang lưu model...")

# Lưu model dưới dạng HDF5 (.h5)
# File chứa:
# - Kiến trúc model
# - Trọng số (weights) đã huấn luyện
# - Trạng thái optimizer
model.save('mnist_cnn_model.h5')

print(f"    ✓ Model đã lưu: mnist_cnn_model.h5")
print(f"    ✓ Kích thước: {os.path.getsize('mnist_cnn_model.h5') / 1024 / 1024:.2f} MB")


# ================================================================
# BƯỚC 2.9: LƯU LỊCH SỬ HUẤN LUYỆN
# ================================================================
print("\n[2.9] Đang lưu lịch sử huấn luyện...")

import json

history_dict = {
    'loss': [float(x) for x in history.history['loss']],
    'accuracy': [float(x) for x in history.history['accuracy']],
    'val_loss': [float(x) for x in history.history['val_loss']],
    'val_accuracy': [float(x) for x in history.history['val_accuracy']]
}

with open('training_history.json', 'w') as f:
    json.dump(history_dict, f, indent=2)

print(f"    ✓ Lịch sử đã lưu: training_history.json")


# ================================================================
# TỔNG KẾT
# ================================================================
print("\n" + "=" * 60)
print(" TỔNG KẾT BƯỚC 2")
print("=" * 60)
print(f"""
    Model đã được huấn luyện thành công!
    
    Kết quả:
    - Độ chính xác (Test Accuracy): {test_acc*100:.2f}%
    - Loss: {test_loss:.4f}
    
    Files đã lưu:
    - mnist_cnn_model.h5: Model đã huấn luyện
    - training_history.json: Lịch sử huấn luyện
    
    Để sử dụng model đã train:
    ```python
    from tensorflow.keras.models import load_model
    model = load_model('mnist_cnn_model.h5')
    ```
""")

print("=" * 60)
print(" HOÀN TẤT BƯỚC 2!")
print(" Tiếp theo: Chạy file 3_predict.py để dự đoán chữ số")
print("=" * 60)

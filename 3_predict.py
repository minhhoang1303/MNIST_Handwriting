# ================================================================
# BƯỚC 3: DỰ ĐOÁN CHỮ SỐ TỪ ẢNH
# ================================================================
# File: 3_predict.py
# Mục tiêu: Load model đã train, dự đoán chữ số từ ảnh
#
# Quy trình dự đoán:
# 1. Load model đã huấn luyện
# 2. Tiền xử lý ảnh đầu vào (28×28, normalize)
# 3. Dự đoán với model.predict()
# 4. Hiển thị kết quả
# ================================================================

"""
GIẢI THÍCH QUY TRÌNH DỰ ĐOÁN:
==============================

┌─────────────────────────────────────────────────────────────┐
│                 QUY TRÌNH DỰ ĐOÁN                           │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ẢNH ĐẦU VÀO                                              │
│  ┌─────────────────────┐                                   │
│  │ Chữ số viết tay    │ ← Ảnh bất kỳ (vẽ tay, scan...)   │
│  │ ████████████████   │                                   │
│  │ ██          ████  │                                   │
│  │ ██     8     ████  │ ← Muốn dự đoán đây là số mấy   │
│  │ ██          ████  │                                   │
│  └─────────────────────┘                                   │
│              │                                              │
│              ▼                                              │
│  TIỀN XỬ LÝ                                              │
│  ┌─────────────────────────────────────────────────────┐  │
│  │ 1. Resize về 28×28 pixels                           │  │
│  │ 2. Chuyển sang grayscale                             │  │
│  │ 3. Normalize: 0-255 → 0-1                           │  │
│  │ 4. Reshape: (28,28,1)                              │  │
│  └─────────────────────────────────────────────────────┘  │
│              │                                              │
│              ▼                                              │
│  FORWARD PASS (Lan truyền xuôi)                           │
│  ┌─────────────────────────────────────────────────────┐  │
│  │ Input ─► Conv ─► Pool ─► Conv ─► Pool ─► Flatten   │  │
│  │       ─► Dense ─► Output                             │  │
│  └─────────────────────────────────────────────────────┘  │
│              │                                              │
│              ▼                                              │
│  KẾT QUẢ ĐẦU RA                                          │
│  ┌─────────────────────────────────────────────────────┐  │
│  │ [0.01, 0.02, 0.05, 0.02, 0.01, 0.03, 0.01, 0.02, │  │
│  │  0.80, 0.03]                                        │  │
│  │  ^ ^   ^   ^   ^   ^   ^   ^   ^   ^               │  │
│  │  0 1   2   3   4   5   6   7   8   9              │  │
│  │                        ▲                              │  │
│  │              Xác suất cao nhất = 80% là số 8         │  │
│  └─────────────────────────────────────────────────────┘  │
│                                                             │
└─────────────────────────────────────────────────────────────┘
"""

# ================================================================
# BƯỚC 3.1: IMPORT THƯ VIỆN
# ================================================================
import numpy as np                  # Xử lý mảng số
import tensorflow as tf              # Load model
from tensorflow.keras.models import load_model  # Load model đã train
import os                          # Kiểm tra file

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

print("=" * 60)
print(" BƯỚC 3: DỰ ĐOÁN CHỮ SỐ TỪ ẢNH")
print("=" * 60)


# ================================================================
# BƯỚC 3.2: LOAD MODEL ĐÃ HUẤN LUYỆN
# ================================================================
print("\n[3.2] Đang load model đã huấn luyện...")

# Kiểm tra file model có tồn tại không
if not os.path.exists('mnist_cnn_model.h5'):
    print("    ✗ Không tìm thấy file model!")
    print("    → Hãy chạy file 2_train.py trước để huấn luyện model")
    exit()

# Load model từ file .h5 (compile=False de tuong thich)
model = load_model('mnist_cnn_model.h5', compile=False)
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print(f"    ✓ Load model thành công!")
print(f"      File: mnist_cnn_model.h5")
print(f"      Tham số: {model.count_params():,}")


# ================================================================
# BƯỚC 3.3: DỰ ĐOÁN VỚI DỮ LIỆU TEST
# ================================================================
print("\n[3.3] Dự đoán với dữ liệu test có sẵn...")

# Load dữ liệu test
data = np.load('mnist_data.npz')
X_test = data['X_test']
Y_test = data['Y_test']

print(f"    ✓ Load dữ liệu test: {X_test.shape}")

# Dự đoán cho 10,000 ảnh test
predictions = model.predict(X_test, verbose=0)
Y_pred = np.argmax(predictions, axis=1)  # Lấy nhãn có xác suất cao nhất
Y_true = np.argmax(Y_test, axis=1)       # Nhãn thật

# Độ chính xác tổng quan
accuracy = np.mean(Y_pred == Y_true)
print(f"\n    ĐỘ CHÍNH XÁC TỔNG QUAN: {accuracy*100:.2f}%")


# ================================================================
# BƯỚC 3.4: TEST VỚI TỪNG MẪU
# ================================================================
print("\n[3.4] Test với từng mẫu cụ thể...")

print("\n    Demo dự đoán 20 mẫu đầu tiên:")
print("    " + "-" * 50)
print("     STT | Thực tế | Dự đoán | Độ chính xác | Kết quả")
print("    " + "-" * 50)

correct = 0
for i in range(20):
    true_label = Y_true[i]           # Nhãn thật
    pred_label = Y_pred[i]           # Nhãn dự đoán
    confidence = predictions[i][pred_label]  # Xác suất dự đoán
    
    # Đánh dấu đúng/sai
    is_correct = true_label == pred_label
    if is_correct:
        correct += 1
    
    status = "✓" if is_correct else "✗"
    
    print(f"     {i+1:3d} |    {true_label}     |    {pred_label}     |  "
          f"{confidence*100:5.1f}%     |  {status}")

print("    " + "-" * 50)
print(f"\n    Tổng kết: {correct}/20 đúng ({correct/20*100:.1f}%)")


# ================================================================
# BƯỚC 3.5: DỰ ĐOÁN XÁC SUẤT CHI TIẾT
# ================================================================
print("\n[3.5] Xem xác suất chi tiết cho 1 mẫu...")

# Chọn 1 mẫu ngẫu nhiên
import random
sample_idx = random.randint(0, len(X_test) - 1)

print(f"\n    Mẫu số: {sample_idx}")
print(f"    Nhãn thật: {Y_true[sample_idx]}")

# Xác suất cho mỗi chữ số
print("\n    Xác suất dự đoán cho mỗi chữ số:")
print("    " + "-" * 40)

for i in range(10):
    prob = predictions[sample_idx][i]
    bar = "█" * int(prob * 20)  # Thanh visualization
    
    # Đánh dấu số được dự đoán
    if i == Y_pred[sample_idx]:
        marker = " ◄◄◄ DỰ ĐOÁN"
    else:
        marker = ""
    
    print(f"     {i}: {prob*100:5.1f}% {bar}{marker}")

print("    " + "-" * 40)

# Kết quả
predicted_digit = Y_pred[sample_idx]
confidence = predictions[sample_idx][predicted_digit]

print(f"\n    ┌{'─'*35}┐")
print(f"    │  Dự đoán: {predicted_digit}                             │")
print(f"    │  Độ chính xác: {confidence*100:.1f}%                       │")
print(f"    └{'─'*35}┘")


# ================================================================
# BƯỚC 3.6: DỰ ĐOÁN ẢNH TỪ FILE
# ================================================================
print("\n[3.6] Dự đoán ảnh từ file...")

print("""
    Để dự đoán ảnh từ file, sử dụng code sau:
    
    ```python
    from PIL import Image
    
    # Đọc ảnh
    img = Image.open('so_5.png').convert('L')  # Convert sang grayscale
    
    # Resize về 28x28
    img = img.resize((28, 28))
    
    # Chuyển sang numpy array
    img_array = np.array(img, dtype=np.float32) / 255.0
    
    # Reshape cho model (1, 28, 28, 1)
    img_array = img_array.reshape(1, 28, 28, 1)
    
    # Dự đoán
    predictions = model.predict(img_array)
    result = np.argmax(predictions)
    confidence = predictions[0][result]
    
    print(f"Số dự đoán: {result}")
    print(f"Độ chính xác: {confidence*100:.1f}%")
    ```
""")


# ================================================================
# BƯỚC 3.7: VẼ BIỂU ĐỒ KẾT QUẢ
# ================================================================
print("\n[3.7] Vẽ biểu đồ phân bố dự đoán...")

try:
    import matplotlib.pyplot as plt
    
    # Tạo figure với 2 subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Subplot 1: Confusion Matrix đơn giản
    labels = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']
    correct_per_digit = [np.sum((Y_pred == i) & (Y_true == i)) for i in range(10)]
    total_per_digit = [np.sum(Y_true == i) for i in range(10)]
    accuracy_per_digit = [correct/total*100 if total > 0 else 0 
                          for correct, total in zip(correct_per_digit, total_per_digit)]
    
    ax1.bar(labels, accuracy_per_digit, color='#4CAF50', alpha=0.8)
    ax1.set_xlabel('Chữ số')
    ax1.set_ylabel('Độ chính xác (%)')
    ax1.set_title('Độ chính xác theo từng chữ số')
    ax1.set_ylim(0, 105)
    ax1.axhline(y=accuracy*100, color='r', linestyle='--', label=f'Trung bình: {accuracy*100:.1f}%')
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)
    
    # Subplot 2: Số lượng mẫu mỗi nhãn
    ax2.bar(labels, total_per_digit, color='#2196F3', alpha=0.8, label='Tổng số')
    ax2.bar(labels, correct_per_digit, color='#4CAF50', alpha=0.8, label='Đúng')
    ax2.set_xlabel('Chữ số')
    ax2.set_ylabel('Số lượng mẫu')
    ax2.set_title('Phân bố dữ liệu test')
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('prediction_results.png', dpi=150)
    print(f"    ✓ Đã lưu biểu đồ: prediction_results.png")
    
except ImportError:
    print("    (Bỏ qua vẽ biểu đồ - cần cài matplotlib)")


# ================================================================
# TỔNG KẾT
# ================================================================
print("\n" + "=" * 60)
print(" TỔNG KẾT BƯỚC 3")
print("=" * 60)
print(f"""
    Model đã được đánh giá và test thành công!
    
    Kết quả:
    - Độ chính xác tổng quan: {accuracy*100:.2f}%
    - Test với 20 mẫu: {correct}/20 đúng
    
    Files đã tạo:
    - prediction_results.png: Biểu đồ kết quả
    
    Sử dụng model để dự đoán ảnh mới:
    ```python
    from tensorflow.keras.models import load_model
    from PIL import Image
    import numpy as np
    
    # Load model
    model = load_model('mnist_cnn_model.h5')
    
    # Đọc và xử lý ảnh
    img = Image.open('path/to/image.png').convert('L')
    img = img.resize((28, 28))
    img_array = np.array(img, dtype=np.float32) / 255.0
    img_array = img_array.reshape(1, 28, 28, 1)
    
    # Dự đoán
    predictions = model.predict(img_array)
    result = np.argmax(predictions)
    print(f"Số dự đoán: {{result}}")
    ```
""")

print("=" * 60)
print(" HOÀN TẤT BƯỚC 3!")
print("=" * 60)
print("\n CHƯƠNG TRÌNH HOÀN TẤT!")
print(" Bạn đã hoàn thành nhận diện chữ số viết tay MNIST!")
print("=" * 60)

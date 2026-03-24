# ================================================================
# BƯỚC 1: TẢI VÀ XỬ LÝ DỮ LIỆU MNIST
# ================================================================
# File: 1_data.py
# Mục tiêu: Tải dữ liệu, tiền xử lý, lưu ra file .npz
#
# Dữ liệu MNIST:
# - 60,000 ảnh huấn luyện (train)
# - 10,000 ảnh kiểm tra (test)
# - Mỗi ảnh: 28×28 pixels, grayscale
# - Nhãn: 0-9 (10 chữ số)
# ================================================================

"""
GIẢI THÍCH CƠ BẢN:
===================

1. DỮ LIỆU TRONG MACHINE LEARNING
   - Input (X): Ảnh đầu vào - 28×28 pixels
   - Output (Y): Nhãn - số 0-9
   
2. TIỀN XỬ LÝ (Preprocessing):
   - Reshape: Thêm chiều cho phù hợp với CNN
   - Normalize: Chuẩn hóa giá trị pixel 0-255 → 0-1
   - One-hot encode: Mã hóa nhãn số → vector

3. TẠI SAO CẦN TIỀN XỬ LÝ?
   - Machine learning hoạt động tốt với dữ liệu nhỏ (0-1)
   - CNN cần reshape đúng format (28,28,1)
"""

# ================================================================
# BƯỚC 1.1: IMPORT THƯ VIỆN
# ================================================================
import tensorflow as tf      # Framework học máy
import numpy as np           # Xử lý mảng số
import os                    # Thao tác file/folder

# Tắt cảnh báo TensorFlow
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

print("=" * 60)
print(" BƯỚC 1: TẢI VÀ XỬ LÝ DỮ LIỆU")
print("=" * 60)


# ================================================================
# BƯỚC 1.2: TẢI DỮ LIỆU MNIST
# ================================================================
print("\n[1.2] Đang tải dữ liệu MNIST...")

# MNIST là dataset có sẵn trong TensorFlow/Keras
# Hàm load_data() sẽ tự động tải về nếu chưa có
# File sẽ được lưu trong: C:\Users\<TÊN>\.keras\datasets\
(X_train, Y_train), (X_test, Y_test) = tf.keras.datasets.mnist.load_data()

print(f"    ✓ Tải thành công!")
print(f"      - Tập huấn luyện: {len(X_train):,} ảnh")
print(f"      - Tập kiểm tra:   {len(X_test):,}  ảnh")
print(f"      - Kích thước:     {X_train[0].shape} pixels")


# ================================================================
# BƯỚC 1.3: KHÁM PHÁ DỮ LIỆU
# ================================================================
print("\n[1.3] Khám phá dữ liệu...")

# Xem thông tin cơ bản
print(f"\n    Cấu trúc dữ liệu:")
print(f"    - X_train: {X_train.shape} (60,000 ảnh, mỗi ảnh 28×28)")
print(f"    - Y_train: {Y_train.shape} (60,000 nhãn)")
print(f"    - X_test:  {X_test.shape} (10,000 ảnh)")
print(f"    - Y_test:  {Y_test.shape} (10,000 nhãn)")

# Xem giá trị pixel
print(f"\n    Giá trị pixel (trước normalize):")
print(f"    - Min: {X_train.min()}")
print(f"    - Max: {X_train.max()}")

# Xem nhãn
print(f"\n    Nhãn (labels):")
unique_labels = np.unique(Y_train)
print(f"    - Các nhãn có trong dữ liệu: {unique_labels}")
print(f"    - Số lượng mỗi nhãn trong tập train:")
for label in unique_labels:
    count = np.sum(Y_train == label)
    print(f"      + Số {label}: {count:,} ảnh")


# ================================================================
# BƯỚC 1.4: TIỀN XỬ LÝ DỮ LIỆU
# ================================================================
print("\n[1.4] Tiền xử lý dữ liệu...")

# --------------------------------
# 1.4.1: RESHAPE - Thêm chiều channel
# --------------------------------
print("\n    [1.4.1] Reshape - Thêm chiều channel...")

# Trước reshape:
#   X_train shape: (60000, 28, 28) = 60,000 ảnh 2D
# 
# Sau reshape:
#   X_train shape: (60000, 28, 28, 1) = 60,000 ảnh 3D
#   Thêm chiều 1 cuối cùng để biểu diễn grayscale (1 channel)
#
# Tại sao cần reshape?
#   - CNN cần ảnh có 3 hoặc 4 chiều: (batch, height, width, channels)
#   - Grayscale = 1 channel, RGB = 3 channels

X_train = X_train.reshape(-1, 28, 28, 1)  # Thêm chiều cuối = 1
X_test  = X_test.reshape(-1, 28, 28, 1)

print(f"      Trước: (60000, 28, 28)")
print(f"      Sau:   {X_train.shape}")

# --------------------------------
# 1.4.2: NORMALIZE - Chuẩn hóa giá trị pixel
# --------------------------------
print("\n    [1.4.2] Normalize - Chuẩn hóa giá trị pixel...")

# Trước normalize:
#   Giá trị pixel: 0 - 255
#   (0 = đen, 255 = trắng)
#
# Sau normalize:
#   Giá trị pixel: 0.0 - 1.0
#
# Tại sao cần normalize?
#   1. Giá trị nhỏ hơn → tính toán nhanh hơn
#   2. Tránh vanishing/exploding gradient
#   3. Model hội tụ nhanh hơn
#   4. Tất cả features có cùng scale

X_train = X_train.astype('float32') / 255.0  # float32 để tiết kiệm RAM
X_test  = X_test.astype('float32') / 255.0

print(f"      Trước: pixel có giá trị 0-255")
print(f"      Sau:   pixel có giá trị 0.0-1.0")
print(f"      Min: {X_train.min():.2f}, Max: {X_train.max():.2f}")

# --------------------------------
# 1.4.3: ONE-HOT ENCODING - Mã hóa nhãn
# --------------------------------
print("\n    [1.4.3] One-hot encoding - Mã hóa nhãn...")

# Trước one-hot:
#   Nhãn là số: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9
#   Ví dụ: Y_train[0] = 5
#
# Sau one-hot:
#   Nhãn thành vector 10 phần tử:
#   Ví dụ: Y_train[0] = [0, 0, 0, 0, 0, 1, 0, 0, 0, 0]
#               vị trí  0  1  2  3  4  5  6  7  8  9
#               giá trị     =1 tại vị trí 5
#
# Tại sao cần one-hot?
#   1. Softmax output trả về xác suất cho 10 lớp
#   2. Cross-entropy loss so sánh 2 vectors
#   3. Biểu diễn xác suất cho mỗi chữ số

Y_train = tf.keras.utils.to_categorical(Y_train, num_classes=10)
Y_test  = tf.keras.utils.to_categorical(Y_test, num_classes=10)

print(f"      Trước: Y_train[0] = {np.argmax(Y_train[0])} (số nguyên)")
print(f"      Sau:   Y_train[0] = {Y_train[0]} (vector)")
print(f"      Shape: {Y_train.shape}")


# ================================================================
# BƯỚC 1.5: LƯU DỮ LIỆU ĐÃ XỬ LÝ
# ================================================================
print("\n[1.5] Lưu dữ liệu đã xử lý...")

# Lưu thành file .npz (NumPy compressed archive)
# File sẽ có tên: mnist_data.npz
np.savez_compressed(
    'mnist_data.npz',
    X_train=X_train,
    Y_train=Y_train,
    X_test=X_test,
    Y_test=Y_test
)

print(f"    ✓ Đã lưu vào file: mnist_data.npz")
print(f"    ✓ Kích thước file: {os.path.getsize('mnist_data.npz') / 1024 / 1024:.2f} MB")


# ================================================================
# BƯỚC 1.6: TỔNG KẾT
# ================================================================
print("\n" + "=" * 60)
print(" TỔNG KẾT BƯỚC 1")
print("=" * 60)
print(f"""
    Dữ liệu đã được xử lý:
    - X_train shape: {X_train.shape} (float32, 0-1)
    - Y_train shape: {Y_train.shape} (one-hot)
    - X_test shape:  {X_test.shape} (float32, 0-1)
    - Y_test shape:  {Y_test.shape} (one-hot)
    
    File đã lưu: mnist_data.npz
    
    Để sử dụng dữ liệu đã xử lý:
    ```python
    data = np.load('mnist_data.npz')
    X_train = data['X_train']
    Y_train = data['Y_train']
    X_test  = data['X_test']
    Y_test  = data['Y_test']
    ```
""")

print("=" * 60)
print(" HOÀN TẤT BƯỚC 1!")
print(" Tiếp theo: Chạy file 2_train.py để xây dựng và huấn luyện model")
print("=" * 60)

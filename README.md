# MNIST Handwritten Digit Recognition
## Dự án nhận diện chữ số viết tay MNIST

Dự án học tập dành cho sinh viên ngành Khoa học Máy tính, giúp hiểu cách hoạt động của **Machine Learning** và **Deep Learning** qua ví dụ đơn giản về nhận diện chữ số viết tay.

---

## Mục lục
1. [Giới thiệu](#giới-thiệu)
2. [Yêu cầu](#yêu-cầu)
3. [Cài đặt](#cài-đặt)
4. [Cách chạy](#cách-chạy)
5. [Cấu trúc project](#cấu-trúc-project)
6. [Kiến trúc CNN](#kiến-trúc-cnn)
7. [Kết quả mong đợi](#kết-quả-mong-đợi)

---

## Giới thiệu

### MNIST Dataset là gì?
- **MNIST** = Modified National Institute of Standards and Technology
- 70,000 ảnh chữ số viết tay (0-9)
- 60,000 ảnh huấn luyện + 10,000 ảnh kiểm tra
- Mỗi ảnh có kích thước 28×28 pixels, grayscale

### Mục tiêu học tập
- Hiểu cách xử lý dữ liệu ảnh
- Hiểu kiến trúc CNN (Convolutional Neural Network)
- Hiểu quy trình huấn luyện và đánh giá model
- Làm quen với TensorFlow/Keras

---

## Yêu cầu

### Phần cứng
- Máy tính có GPU (khuyến nghị để huấn luyện nhanh hơn)
- Ít nhất 4GB RAM

### Phần mềm
- Python 3.8 - 3.11
- TensorFlow 2.x
- NumPy
- Matplotlib
- Pillow (để xử lý ảnh)

---

## Cài đặt

### 1. Tạo môi trường ảo (khuyến nghị)
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### 2. Cài đặt thư viện
```bash
pip install tensorflow numpy matplotlib pillow
```

Hoặc sử dụng file `requirements.txt`:
```bash
pip install -r requirements.txt
```

---

## Cách chạy

Chạy **lần lượt** theo thứ tự 1 → 2 → 3 → 4:

### Bước 1: Tải và xử lý dữ liệu
```bash
python 1_data.py
```
**Output:**
- File `mnist_data.npz` chứa dữ liệu đã xử lý

### Bước 2: Xây dựng và huấn luyện model
```bash
python 2_train.py
```
**Output:**
- File `mnist_cnn_model.h5` - Model đã huấn luyện
- File `training_history.json` - Lịch sử huấn luyện
- Thời gian huấn luyện: ~5-10 phút (tùy máy)

### Bước 3: Dự đoán và đánh giá
```bash
python 3_predict.py
```
**Output:**
- File `prediction_results.png` - Biểu đồ kết quả
- Thông tin độ chính xác của model

### Bước 4: Giao diện vẽ chữ số (GUI)
```bash
python 4_draw_predict.py
```
**Output:**
- Cửa sổ giao diện cho phép vẽ chữ số bằng chuột
- Nút **DỰ ĐOÁN**: Nhận diện chữ số đã vẽ
- Nút **XÓA**: Xóa canvas để vẽ chữ số mới
- Hiển thị xác suất cho mỗi chữ số 0-9

---

## Cấu trúc project

```
MNIST_Handwriting/
├── 1_data.py              # Bước 1: Tải & xử lý dữ liệu
├── 2_train.py             # Bước 2: Xây dựng & huấn luyện CNN
├── 3_predict.py           # Bước 3: Dự đoán & đánh giá
├── 4_draw_predict.py      # Bước 4: Giao diện vẽ chữ số (GUI)
├── requirements.txt       # Danh sách thư viện cần cài
├── README.md              # File này
│
├── mnist_data.npz         # (Tự động tạo) Dữ liệu đã xử lý
├── mnist_cnn_model.h5     # (Tự động tạo) Model đã huấn luyện
├── training_history.json  # (Tự động tạo) Lịch sử huấn luyện
└── prediction_results.png # (Tự động tạo) Biểu đồ kết quả
```

---

## Kiến trúc CNN

### Sơ đồ kiến trúc

```
┌─────────────────────────────────────────────────────────────────┐
│                    KIẾN TRÚC CNN                                │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ẢNH ĐẦU VÀO (28×28 pixels)                                   │
│  ┌─────────────────────┐                                       │
│  │ ████████████████   │                                       │
│  │ ██          ████  │                                       │
│  │ ██  CHỮ SỐ  ████  │ ← Ví dụ: số "5" viết tay            │
│  │ ██          ████  │                                       │
│  │ ████████████████   │                                       │
│  └─────────────────────┘                                       │
│                      │                                          │
│                      ▼                                          │
│  ════════════════════════════════════════════════════════       │
│                                                                 │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ BLOCK 1: Trích xuất đặc trưng cơ bản                    │   │
│  │                                                         │   │
│  │ Conv2D(32, 3×3, relu)   →  28×28×32                     │   │
│  │           │                                            │   │
│  │ MaxPool2D(2×2)         →  14×14×32                     │   │
│  └─────────────────────────────────────────────────────────┘   │
│                      │                                          │
│                      ▼                                          │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ BLOCK 2: Trích xuất đặc trưng phức tạp hơn              │   │
│  │                                                         │   │
│  │ Conv2D(64, 3×3, relu)   →  14×14×64                     │   │
│  │           │                                            │   │
│  │ MaxPool2D(2×2)         →  7×7×64                       │   │
│  └─────────────────────────────────────────────────────────┘   │
│                      │                                          │
│                      ▼                                          │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ BLOCK 3: Đặc trưng chi tiết nhất                        │   │
│  │                                                         │   │
│  │ Conv2D(64, 3×3, relu)   →  7×7×64                      │   │
│  └─────────────────────────────────────────────────────────┘   │
│                      │                                          │
│                      ▼                                          │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ Flatten: 7×7×64 = 3,136 ──► Vector 3,136 chiều        │   │
│  └─────────────────────────────────────────────────────────┘   │
│                      │                                          │
│                      ▼                                          │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ OUTPUT: Dense(10, softmax)                              │   │
│  │                                                         │   │
│  │ [0.01, 0.02, 0.05, 0.02, 0.01, 0.03, 0.01, 0.02, │   │
│  │  0.80, 0.03]                                           │   │
│  │  ^ ^   ^   ^   ^   ^   ^   ^   ^   ^                 │   │
│  │  0 1   2   3   4   5   6   7   8   9                │   │
│  │                            ▲                            │   │
│  │               Số "8" có xác suất cao nhất: 80%          │   │
│  └─────────────────────────────────────────────────────────┘   │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### Giải thích các lớp

| Lớp | Chức năng | Output Shape |
|-----|-----------|--------------|
| Input | Ảnh 28×28 pixels | (28, 28, 1) |
| Conv2D(32) | Trích xuất đặc trưng cơ bản (đường thẳng, cạnh) | (28, 28, 32) |
| MaxPool2D | Giảm kích thước, giữ thông tin quan trọng | (14, 14, 32) |
| Conv2D(64) | Trích xuất đặc trưng phức tạp (góc, hình) | (14, 14, 64) |
| MaxPool2D | Giảm kích thước | (7, 7, 64) |
| Conv2D(64) | Đặc trưng chi tiết nhất | (7, 7, 64) |
| Flatten | Chuyển ma trận → vector | (3136,) |
| Dense(10) | Phân loại 10 chữ số (softmax) | (10,) |

### Tổng số tham số: ~93,000

---

## Kết quả mong đợi

### Sau Bước 1 (1_data.py)
```
✓ Tải thành công!
  - Tập huấn luyện: 60,000 ảnh
  - Tập kiểm tra:   10,000 ảnh
  - Kích thước:     (28, 28) pixels
✓ Đã lưu vào file: mnist_data.npz
```

### Sau Bước 2 (2_train.py)
```
Độ chính xác (Test Accuracy): ~98-99%
Loss: ~0.05

Epoch 1/5
  1875/1875 [======] - 45s 24ms/step - loss: 0.2000 - accuracy: 0.9400 - val_loss: 0.0800 - val_accuracy: 0.9750
Epoch 2/5
  ...
✓ Model đã lưu: mnist_cnn_model.h5
```

### Sau Bước 3 (3_predict.py)
```
ĐỘ CHÍNH XÁC TỔNG QUAN: 98.50%

Mẫu số: 1234
Nhãn thật: 5
Xác suất dự đoán:
  0:   0.0%
  1:   0.0%
  2:   0.1%
  3:   0.2%
  4:   0.0%
  5:  95.8% ◄◄◄ DỰ ĐOÁN
  6:   0.0%
  7:   0.1%
  8:   0.3%
  9:   0.1%
```

---

## Cách sử dụng model cho ảnh mới

```python
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np

# Load model đã huấn luyện
model = load_model('mnist_cnn_model.h5')

# Đọc ảnh chữ số viết tay của bạn
img = Image.open('chuso_5.png').convert('L')  # Convert sang grayscale

# Resize về 28x28 (kích thước MNIST)
img = img.resize((28, 28))

# Chuyển sang numpy array và normalize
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

---

## Giao diện vẽ chữ số (Bước 4)

File `4_draw_predict.py` cung cấp giao diện đồ họa cho phép bạn vẽ chữ số bằng chuột và xem kết quả dự đoán.

### Giao diện

```
┌─────────────────────────────────────────────────────────────────┐
│              CỬA SỔ GIAO DIỆN VẼ CHỮ SỐ                         │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ✏️ VẼ CHỮ SỐ VIẾT TAY                                        │
│  Vẽ chữ số 0-9 bằng chuột trái                               │
│                                                                 │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │                                                         │   │
│  │         KHU VỰC VẼ (280×280 pixels)                   │   │
│  │         Vẽ chữ số bằng chuột ở đây                    │   │
│  │                                                         │   │
│  └─────────────────────────────────────────────────────────┘   │
│                                                                 │
│       [  DỰ ĐOÁN  ]          [  XÓA  ]                         │
│                                                                 │
│  📊 KẾT QUẢ DỰ ĐOÁN                                           │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │    Chữ số:  5          Độ chính xác: 95.8%           │   │
│  │    0: 0.0%  1: 0.0%  2: 0.1%  3: 0.2%  4: 0.0%      │   │
│  │    5:95.8%  6: 0.0%  7: 0.1%  8: 0.3%  9: 0.1%      │   │
│  └─────────────────────────────────────────────────────────┘   │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### Cách sử dụng

1. Chạy `python 4_draw_predict.py`
2. Cửa sổ giao diện sẽ hiện ra
3. **Vẽ chữ số** bằng chuột trái trên canvas đen
4. Nhấn nút **DỰ ĐOÁN** để xem kết quả
5. Nhấn nút **XÓA** để xóa và vẽ lại

### Mẹo vẽ

- Vẽ **to và rõ ràng** để kết quả chính xác hơn
- Chữ số nên **nằm giữa** canvas
- Không vẽ quá mỏng hoặc quá dày
- Vẽ theo **phong cách viết tay** (không cần vẽ hoàn hảo)

---

## Các khái niệm quan trọng

### 1. Tiền xử lý dữ liệu
- **Normalization**: Chuẩn hóa pixel từ 0-255 → 0-1
- **Reshape**: Thêm chiều channel cho ảnh (28,28) → (28,28,1)
- **One-hot encoding**: Mã hóa nhãn số → vector xác suất

### 2. Convolution (Tích chập)
- Bộ lọc (filter) trượt trên ảnh
- Trích xuất đặc trưng như cạnh, góc, hình dạng
- Nhiều filters = nhiều đặc trưng được trích xuất

### 3. Pooling (Gộp)
- Giảm kích thước ảnh
- Giữ thông tin quan trọng nhất
- Giảm computation và overfitting

### 4. Activation Function
- **ReLU**: Loại bỏ giá trị âm, chỉ giữ dương
- **Softmax**: Chuyển output thành xác suất

---

## Gỡ lỗi

### Lỗi: "No module named 'tensorflow'"
```bash
pip install tensorflow
```

### Lỗi: "No module named 'matplotlib'"
```bash
pip install matplotlib
```

### Lỗi: Model dự đoán sai tất cả
- Kiểm tra xem đã xóa model cũ chưa: `del mnist_cnn_model.h5`
- Chạy lại `python 2_train.py` để huấn luyện model mới

### Lỗi: Python không import được file bắt đầu bằng số
- File đã được đặt tên với số ở đầu (1_data.py, 2_train.py...)
- Đây là **hợp lệ** vì chúng ta chạy trực tiếp bằng `python 1_data.py`
- Python chỉ không cho **import** file bắt đầu bằng số

---

## Liên hệ & Hỗ trợ

Nếu có câu hỏi hoặc gặp vấn đề, vui lòng tạo Issue trên GitHub.

---

**Chúc các bạn học tập vui vẻ! 🎓**

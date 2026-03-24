# ================================================================
# BƯỚC 4: GIAO DIỆN VẼ CHỮ SỐ VÀ DỰ ĐOÁN (CẢI TIẾN)
# ================================================================
# File: 4_draw_predict.py
# Mục tiêu: Cải thiện độ chính xác khi nhận diện chữ số khó
# ================================================================

import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageDraw, ImageOps
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

print("=" * 60)
print(" BƯỚC 4: GIAO DIỆN VẼ CHỮ SỐ (CẢI TIẾN)")
print("=" * 60)


# ================================================================
# LOAD MODEL
# ================================================================
def load_trained_model():
    if not os.path.exists('mnist_cnn_model.h5'):
        print("    ✗ Khong tim thay file model!")
        print("    → Hay chay file 2_train.py truoc")
        return None
    
    # Load model va compile lai de tuong thich voi TensorFlow moi
    model = load_model('mnist_cnn_model.h5', compile=False)
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    print("    ✓ Load model thanh cong!")
    return model

print("\n[1] Đang load model...")
model = load_trained_model()
if model is None:
    input("\nNhấn Enter để thoát...")
    exit()


# ================================================================
# LỚP ỨNG DỤNG
# ================================================================
class DrawingApp:
    def __init__(self, root, model):
        self.root = root
        self.model = model
        
        # Kích thước canvas - 400 chia 20 = 20, 420 chia 15 = 28
        self.canvas_size = 420  # Chia 15 = 28
        self.brush_size = 20   # Kích thước cọ vẽ mặc định
        
        # Tạo ảnh PIL
        self.image = Image.new('L', (self.canvas_size, self.canvas_size), 0)
        self.draw = ImageDraw.Draw(self.image)
        
        # Cấu hình cửa sổ
        self.root.title("MNIST - Ve chu so de du doan")
        self.root.configure(bg='#2b2b2b')
        
        # Kích thước cửa sổ
        self.root.geometry("900x750")
        
        self.create_widgets()
    
    
    def create_widgets(self):
        """Tạo giao diện"""
        
        # ====================================
        # TIÊU ĐỀ
        # ====================================
        title = tk.Label(
            self.root,
            text="✏️ VE CHU SO VIET TAY - MNIST",
            font=("Arial", 18, "bold"),
            fg="white",
            bg="#2b2b2b"
        )
        title.pack(pady=10)
        
        # ====================================
        # KHUNG CHÍNH - 2 CỘT
        # ====================================
        main_frame = tk.Frame(self.root, bg="#2b2b2b")
        main_frame.pack(fill="both", expand=True, padx=20)
        
        # CỘT TRÁI: Canvas vẽ
        left_frame = tk.Frame(main_frame, bg="#2b2b2b")
        left_frame.pack(side="left", padx=10)
        
        # Canvas vẽ
        canvas_border = tk.Frame(left_frame, bg="#404040", bd=2)
        canvas_border.pack()
        
        self.canvas = tk.Canvas(
            canvas_border,
            width=self.canvas_size,
            height=self.canvas_size,
            bg="black",
            cursor="crosshair"
        )
        self.canvas.pack()
        
        # Gắn sự kiện chuột
        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<Button-1>", self.paint)
        
        # Nút bấm bên dưới canvas
        btn_frame = tk.Frame(left_frame, bg="#2b2b2b")
        btn_frame.pack(pady=15)
        
        # Nút DU DOAN
        predict_btn = tk.Button(
            btn_frame,
            text="🔮 DU DOAN",
            font=("Arial", 16, "bold"),
            width=12,
            height=2,
            bg="#4CAF50",
            fg="white",
            command=self.predict_digit
        )
        predict_btn.grid(row=0, column=0, padx=10)
        
        # Nút XOA
        clear_btn = tk.Button(
            btn_frame,
            text="🗑️ XOA",
            font=("Arial", 16, "bold"),
            width=12,
            height=2,
            bg="#f44336",
            fg="white",
            command=self.clear_canvas
        )
        clear_btn.grid(row=0, column=1, padx=10)
        
        # ====================================
        # CỘT PHẢI: Kết quả
        # ====================================
        right_frame = tk.Frame(main_frame, bg="#2b2b2b")
        right_frame.pack(side="left", padx=10, fill="both")
        
        # Tiêu đề kết quả
        result_title = tk.Label(
            right_frame,
            text="📊 KET QUA DU DOAN",
            font=("Arial", 16, "bold"),
            fg="#4CAF50",
            bg="#2b2b2b"
        )
        result_title.pack(pady=(0, 10))
        
        # Khung hiển thị chữ số DỰ ĐOÁN - LỚN
        result_box = tk.Frame(
            right_frame,
            bg="#404040",
            bd=3,
            relief="sunken"
        )
        result_box.pack(pady=10)
        
        # Chữ số dự đoán - RẤT LỚN
        self.digit_label = tk.Label(
            result_box,
            text="?",
            font=("Arial", 100, "bold"),
            fg="#FFD700",
            bg="#202020",
            width=5,
            height=3,
            relief="sunken",
            bd=5
        )
        self.digit_label.pack(pady=20, padx=30)
        
        # Độ chính xác
        self.confidence_label = tk.Label(
            result_box,
            text="Do chinh xac: --%",
            font=("Arial", 14),
            fg="white",
            bg="#404040"
        )
        self.confidence_label.pack(pady=5)
        
        # Tiêu đề xác suất
        prob_title = tk.Label(
            right_frame,
            text="Xac suat cho moi chu so:",
            font=("Arial", 12),
            fg="white",
            bg="#2b2b2b"
        )
        prob_title.pack(pady=(20, 5))
        
        # Khung xác suất
        prob_box = tk.Frame(right_frame, bg="#2b2b2b")
        prob_box.pack()
        
        # Tạo 10 nhãn xác suất (2 hàng x 5)
        self.prob_labels = []
        colors = ['#ff5722', '#e91e63', '#9c27b0', '#673ab7', '#3f51b5',
                  '#2196f3', '#00bcd4', '#4caf50', '#ff9800', '#ffeb3b']
        
        for i in range(10):
            label = tk.Label(
                prob_box,
                text=f"{i}: --%",
                font=("Courier", 12),
                fg="gray",
                bg="#333333",
                width=10,
                relief="raised",
                bd=2
            )
            row = i // 5
            col = i % 5
            label.grid(row=row, column=col, padx=3, pady=3)
            self.prob_labels.append(label)
        
        # Preview 28x28
        preview_title = tk.Label(
            right_frame,
            text="Preview 28x28 (thuc te gui vao model):",
            font=("Arial", 10),
            fg="gray",
            bg="#2b2b2b"
        )
        preview_title.pack(pady=(20, 5))
        
        # Canvas preview
        preview_canvas_frame = tk.Frame(right_frame, bg="#404040", bd=2)
        preview_canvas_frame.pack()
        
        self.preview_canvas = tk.Canvas(
            preview_canvas_frame,
            width=140,
            height=140,
            bg="black"
        )
        self.preview_canvas.pack()
        
        # Mẹo
        tip = tk.Label(
            self.root,
            text="💡 Meo: Ve to va ro rang | So 7 nen co gach ngang | So 8 ve day du 2 vong",
            font=("Arial", 10),
            fg="#666666",
            bg="#2b2b2b"
        )
        tip.pack(pady=10)
    
    
    def paint(self, event):
        """Vẽ lên canvas"""
        x1 = event.x - self.brush_size
        y1 = event.y - self.brush_size
        x2 = event.x + self.brush_size
        y2 = event.y + self.brush_size
        
        # Vẽ trên canvas
        self.canvas.create_oval(x1, y1, x2, y2, fill="white", outline="white")
        
        # Vẽ trên ảnh PIL
        self.draw.ellipse([x1, y1, x2, y2], fill=255, outline=255)
    
    
    def clear_canvas(self):
        """Xóa canvas"""
        self.canvas.delete("all")
        self.preview_canvas.delete("all")
        self.image = Image.new('L', (self.canvas_size, self.canvas_size), 0)
        self.draw = ImageDraw.Draw(self.image)
        self.digit_label.config(text="?", fg="#FFD700")
        self.confidence_label.config(text="Do chinh xac: --%")
        for label in self.prob_labels:
            label.config(text="--: --%", fg="gray")
    
    
    def preprocess_image(self):
        """
        Tien xu ly anh:
        1. Resize ve 28x28
        2. Tim bounding box
        3. Can giua
        4. Invert
        5. Normalize
        """
        # Resize ve 28x28
        img_resized = self.image.resize((28, 28), Image.Resampling.LANCZOS)
        img_array = np.array(img_resized)
        
        # Tim bounding box
        rows = np.any(img_array > 10, axis=1)
        cols = np.any(img_array > 10, axis=0)
        
        if not np.any(rows) or not np.any(cols):
            return None
        
        # Lay bounding box
        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]
        
        # Cat bounding box
        cropped = img_array[rmin:rmax+1, cmin:cmax+1]
        
        # Tao anh 28x28 moi de can giua
        centered = np.zeros((28, 28), dtype=np.uint8)
        
        # Tinh vi tri dat
        h, w = cropped.shape
        y_offset = (28 - h) // 2
        x_offset = (28 - w) // 2
        
        y_offset = max(0, min(y_offset, 28 - h))
        x_offset = max(0, min(x_offset, 28 - w))
        
        # Dat noi dung vao giua
        centered[y_offset:y_offset+h, x_offset:x_offset+w] = cropped
        
        # Invert
        centered = 255 - centered
        
        # Normalize
        centered = centered.astype(np.float32) / 255.0
        centered = centered.reshape(1, 28, 28, 1)
        
        return centered
    
    
    def update_preview(self, img_array):
        """Cap nhat preview 28x28"""
        self.preview_canvas.delete("all")
        
        # Chuyen ve hien thi
        preview = (img_array[0, :, :, 0] * 255).astype(np.uint8)
        preview = 255 - preview
        
        # Resize 5 lan
        preview_img = Image.fromarray(preview, mode='L')
        preview_img = preview_img.resize((140, 140), Image.Resampling.NEAREST)
        
        # Ve len preview
        for y in range(140):
            for x in range(140):
                pixel = preview_img.getpixel((x, y))
                if pixel > 10:
                    self.preview_canvas.create_rectangle(
                        x, y, x+1, y+1,
                        fill="#00FF00",
                        outline=""
                    )
    
    
    def predict_digit(self):
        """Du doan chu so"""
        img_array = self.preprocess_image()
        
        if img_array is None:
            self.digit_label.config(text="⚠️", fg="#FF9800")
            self.confidence_label.config(text="Ve chu so truoc!")
            return
        
        # Cap nhat preview
        self.update_preview(img_array)
        
        # Du doan
        predictions = self.model.predict(img_array, verbose=0)
        
        # Lay ket qua
        predicted_digit = np.argmax(predictions[0])
        confidence = predictions[0][predicted_digit]
        
        # Cap nhat giao dien
        if confidence > 0.8:
            color = "#00FF00"  # Xanh la - chắc chắn
        elif confidence > 0.5:
            color = "#FFD700"  # Vàng - khả năng cao
        else:
            color = "#FF9800"  # Cam - không chắc chắn
        
        self.digit_label.config(text=str(predicted_digit), fg=color)
        self.confidence_label.config(text=f"Do chinh xac: {confidence*100:.1f}%")
        
        # Cap nhat xac suat
        colors = ['#ff5722', '#e91e63', '#9c27b0', '#673ab7', '#3f51b5',
                  '#2196f3', '#00bcd4', '#4caf50', '#ff9800', '#ffeb3b']
        
        for i in range(10):
            prob = predictions[0][i]
            is_predicted = (i == predicted_digit)
            self.prob_labels[i].config(
                text=f"{i}:{prob*100:5.1f}%",
                fg=colors[i] if is_predicted else "#888888",
                bg="#2b2b2b" if is_predicted else "#333333"
            )


# ================================================================
# CHAY UNG DUNG
# ================================================================
print("\n[2] Dang tao giao dien...")

root = tk.Tk()
app = DrawingApp(root, model)

print("    ✓ Giao diện đã sẵn sàng!")
print("    → Dong cua so de ket thuc")

root.mainloop()


print("\n" + "=" * 60)
print(" HOAN TAT BƯỚC 4!")
print("=" * 60)

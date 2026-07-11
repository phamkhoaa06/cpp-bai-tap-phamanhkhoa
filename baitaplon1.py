import sys
import os
import cv2
import easyocr
import re
import csv
import numpy as np
from datetime import datetime
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QLabel,
                             QPushButton, QVBoxLayout, QHBoxLayout, QGridLayout, QFileDialog)
from PyQt6.QtGui import QImage, QPixmap, QFont
from PyQt6.QtCore import QThread, pyqtSignal, QTimer, Qt
from ultralytics import YOLO

# Từ điển tỉnh thành Việt Nam
PROVINCE_DICT = {
    "11": "Cao Bằng", "12": "Lạng Sơn", "14": "Quảng Ninh", "15": "Hải Phòng",
    "17": "Thái Bình", "18": "Nam Định", "19": "Phú Thọ", "20": "Thái Nguyên",
    "21": "Yên Bái", "22": "Tuyên Quang", "23": "Hà Giang", "24": "Lào Cai",
    "25": "Lai Châu", "26": "Sơn La", "27": "Điện Biên", "28": "Hòa Bình",
    "29": "Hà Nội", "30": "Hà Nội", "31": "Hà Nội", "32": "Hà Nội",
    "33": "Hà Nội", "34": "Hải Dương", "35": "Ninh Bình", "36": "Thanh Hóa",
    "37": "Nghệ An", "38": "Hà Tĩnh", "43": "Đà Nẵng", "47": "Đắk Lắk",
    "48": "Đắk Nông", "49": "Lâm Đồng", "50": "TP Hồ Chí Minh", "51": "TP Hồ Chí Minh",
    "52": "TP Hồ Chí Minh", "53": "TP Hồ Chí Minh", "54": "TP Hồ Chí Minh", "55": "TP Hồ Chí Minh",
    "56": "TP Hồ Chí Minh", "57": "TP Hồ Chí Minh", "58": "TP Hồ Chí Minh", "59": "TP Hồ Chí Minh",
    "60": "Đồng Nai", "61": "Bình Dương", "62": "Long An", "63": "Tiền Giang",
    "64": "Vĩnh Long", "65": "Cần Thơ", "66": "Đồng Tháp", "67": "An Giang",
    "68": "Kiên Giang", "69": "Cà Mau", "70": "Tây Ninh", "71": "Bến Tre",
    "72": "Bà Rịa - Vũng Tàu", "73": "Quảng Bình", "74": "Quảng Trị", "75": "Thừa Thiên Huế",
    "76": "Quảng Ngãi", "77": "Bình Định", "78": "Phú Yên", "79": "Khánh Hòa",
    "81": "Gia Lai", "82": "Kon Tum", "83": "Sóc Trăng", "84": "Trà Vinh",
    "85": "Ninh Thuận", "86": "Bình Thuận", "88": "Vĩnh Phúc", "89": "Hưng Yên",
    "90": "Hà Nam", "92": "Quảng Nam", "93": "Bình Phước", "94": "Bạc Liêu",
    "95": "Hậu Giang", "97": "Bắc Kạn", "98": "Bắc Giang", "99": "Bắc Ninh"
}
CSV_FILE = "ketqua_nhandien.csv"


# --- LUỒNG NGẦM XỬ LÝ AI CHUYÊN BIỆT (WORKER THREAD) ---
class AIWorker(QThread):
    result_ready = pyqtSignal(tuple)

    def __init__(self):
        super().__init__()
        self.frame_to_process = None
        self.reader = easyocr.Reader(['en'])
        self.yolo_model = YOLO("yolov8n.pt") if os.path.exists("yolov8n.pt") else None

    def set_frame(self, frame):
        self.frame_to_process = frame.copy()

    def run(self):
        if self.frame_to_process is None:
            return

        img = self.frame_to_process
        self.frame_to_process = None

        # --- [TỐI ƯU 1]: CHUẨN HÓA KÍCH THƯỚC ẢNH ĐẦU VÀO ĐỂ TRÁNH ẢNH QUÁ TO/QUÁ NHỎ ---
        h_orig, w_orig, _ = img.shape
        target_width = 800
        if w_orig > target_width or w_orig < 400:
            scale = target_width / w_orig
            target_height = int(h_orig * scale)
            img = cv2.resize(img, (target_width, target_height), interpolation=cv2.INTER_AREA)

        cropped_img = img
        is_cropped = False

        # Bước 1: Chạy YOLO cắt biển số
        if self.yolo_model is not None:
            yolo_results = self.yolo_model(img, verbose=False)
            for result in yolo_results:
                boxes = result.boxes
                if len(boxes) > 0:
                    x1, y1, x2, y2 = map(int, boxes[0].xyxy[0])
                    h, w, _ = img.shape
                    # Cắt rộng hơn biên một chút (padding 5px) để tránh mất nét chữ ngoài rìa
                    padding = 5
                    y1_pad = max(0, y1 - padding)
                    y2_pad = min(h, y2 + padding)
                    x1_pad = max(0, x1 - padding)
                    x2_pad = min(w, x2 + padding)

                    cropped_img = img[y1_pad:y2_pad, x1_pad:x2_pad]
                    is_cropped = True
                    break

        # --- [TỐI ƯU 2]: TIỀN XỬ LÝ VÙNG CẮT CHO EASYOCR DỄ ĐỌC ---
        if is_cropped:
            # 1. Phóng to vùng biển số nếu kích thước quá nhỏ
            crop_h, crop_w, _ = cropped_img.shape
            if crop_w < 200:
                scale_factor = 2.0
                cropped_img = cv2.resize(cropped_img, (0, 0), fx=scale_factor, fy=scale_factor,
                                         interpolation=cv2.INTER_CUBIC)

            # 2. Chuyển sang ảnh xám và tăng nhẹ độ tương phản
            gray = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2GRAY)
            cropped_img = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
            # EasyOCR đọc tốt nhất trên ảnh RGB, chuyển ngược lại xám -> RGB 3 kênh
            cropped_img = cv2.cvtColor(cropped_img, cv2.COLOR_GRAY2BGR)

        # Bước 2: Chạy EasyOCR đọc chữ
        result = self.reader.readtext(cropped_img)

        # Nếu áp dụng xử lý ảnh nhị phân mà EasyOCR vẫn thất bại, thử quét lại trên ảnh gốc
        if not result and is_cropped:
            result = self.reader.readtext(img)

        if not result:
            # Gửi tín hiệu rỗng về để UI xóa các ký tự cũ
            self.result_ready.emit(("KHÔNG ĐỌC ĐƯỢC", 0.0, "Không xác định", "Không xác định"))
            return

        raw_texts = [r[1] for r in result]
        confidences = [r[2] for r in result]
        full_text = "".join(raw_texts).replace(" ", "").upper()
        avg_confidence = (sum(confidences) / len(confidences)) * 100

        if full_text.startswith("6O4") or full_text.startswith("604"):
            full_text = "60A" + full_text[3:]
        clean_plate = re.sub(r'[^A-Z0-9]', '', full_text)

        if len(clean_plate) >= 2:
            ma_tinh = clean_plate[:2]
            ma_tinh = ma_tinh.replace('B', '3').replace('O', '0').replace('D', '0').replace('G', '6')
            clean_plate = ma_tinh + clean_plate[2:]

        plate = clean_plate
        vehicle_type = "Không xác định"
        match_letter = re.search(r'[A-Z]', clean_plate)
        if match_letter:
            idx = match_letter.start()
            if idx + 1 < len(clean_plate) and clean_plate[idx + 1].isdigit():
                remaining_digits = len(clean_plate[idx + 1:])
                if remaining_digits == 5:
                    insert_idx = idx + 1
                    vehicle_type = "Ô tô"
                elif remaining_digits == 4:
                    insert_idx = idx + 2
                    vehicle_type = "Xe máy"
                else:
                    insert_idx = idx + 1
            else:
                insert_idx = idx + 2
                vehicle_type = "Ô tô"
            plate = clean_plate[:insert_idx] + '-' + clean_plate[insert_idx:]

        if len(clean_plate) >= 4:
            province_code = plate[:2]
            province_name = PROVINCE_DICT.get(province_code, "Không xác định")
            self.result_ready.emit((plate, round(avg_confidence, 2), province_name, vehicle_type))


# --- GIAO DIỆN ĐỒ HỌA CHÍNH (UI THREAD) ---
class ALPRDesktopApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("HỆ THỐNG NHẬN DIỆN BIỂN SỐ XE - MULTI-THREAD GUI")
        self.setGeometry(100, 100, 1050, 600)

        self.setStyleSheet("""
            QMainWindow { background-color: #f4f7f6; }
            QLabel { color: #2c3e50; font-family: 'Segoe UI', Arial; }
            QPushButton { 
                background-color: #a2c2e8; color: #1a5276; font-weight: bold; 
                border: 1px solid #8cb4e0; border-radius: 8px; padding: 10px; 
            }
            QPushButton:hover { background-color: #bee3db; }
            QPushButton:disabled { background-color: #d6dbdf; color: #7f8c8d; }
            .card { 
                background-color: #ffffff; border: 1px solid #e0e0e0; 
                border-radius: 12px; padding: 15px; 
            }
        """)

        self.cap = None
        self.current_frame = None
        self.auto_scan_enabled = False

        self.ai_worker = AIWorker()
        self.ai_worker.result_ready.connect(self.display_ai_results)

        self.camera_timer = QTimer()
        self.camera_timer.timeout.connect(self.update_camera_frame)

        self.auto_scan_timer = QTimer()
        self.auto_scan_timer.timeout.connect(self.trigger_async_ai)

        self.init_csv()
        self.initUI()

    def init_csv(self):
        if not os.path.exists(CSV_FILE):
            with open(CSV_FILE, mode='w', newline='', encoding='utf-8-sig') as f:
                writer = csv.writer(f)
                writer.writerow(["Thời gian", "Nguồn", "Biển số", "Độ tin cậy", "Địa phương", "Loại xe"])

    def initUI(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(20)

        # --- CỘT TRÁI: KHUNG HIỂN THỊ ---
        left_layout = QVBoxLayout()
        self.camera_label = QLabel("CAMERA CHƯA KÍCH HOẠT VÀ CHƯA TẢI ẢNH")
        self.camera_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.camera_label.setStyleSheet("""
            background-color: #ffffff; border: 2px dashed #a2c2e8; 
            border-radius: 12px; color: #7f8c8d; font-size: 16px; font-weight: bold;
        """)
        self.camera_label.setFixedSize(640, 480)
        left_layout.addWidget(self.camera_label)
        main_layout.addLayout(left_layout)

        # --- CỘT PHẢI: THÔNG TIN & ĐIỀU KHIỂN ---
        right_layout = QVBoxLayout()
        right_layout.setSpacing(15)

        info_card = QWidget()
        info_card.setObjectName("Card")
        info_card.setStyleSheet("background-color: #ffffff; border: 1px solid #e0e0e0; border-radius: 12px;")
        card_layout = QVBoxLayout(info_card)
        card_layout.setContentsMargins(20, 20, 20, 20)

        title = QLabel("KẾT QUẢ PHÂN TÍCH AI")
        title.setFont(QFont("Segoe UI", 14, QFont.Weight.Bold))
        title.setStyleSheet("color: #1a5276; margin-bottom: 10px;")
        card_layout.addWidget(title)

        grid = QGridLayout()
        grid.setSpacing(10)

        lbl_p = QLabel("Biển số:");
        lbl_p.setFont(QFont("Segoe UI", 11))
        self.val_plate = QLabel("---");
        self.val_plate.setFont(QFont("Segoe UI", 20, QFont.Weight.Bold))
        self.val_plate.setStyleSheet("color: #2980b9; background-color: #e8f4f8; padding: 5px; border-radius: 6px;")

        lbl_l = QLabel("Địa phương:");
        lbl_l.setFont(QFont("Segoe UI", 11))
        self.val_local = QLabel("---");
        self.val_local.setFont(QFont("Segoe UI", 13, QFont.Weight.Bold))

        lbl_t = QLabel("Loại xe:");
        lbl_t.setFont(QFont("Segoe UI", 11))
        self.val_type = QLabel("---");
        self.val_type.setFont(QFont("Segoe UI", 13, QFont.Weight.Bold))

        lbl_c = QLabel("Độ tin cậy:");
        lbl_c.setFont(QFont("Segoe UI", 11))
        self.val_conf = QLabel("---");
        self.val_conf.setFont(QFont("Segoe UI", 11))

        grid.addWidget(lbl_p, 0, 0);
        grid.addWidget(self.val_plate, 0, 1)
        grid.addWidget(lbl_l, 1, 0);
        grid.addWidget(self.val_local, 1, 1)
        grid.addWidget(lbl_t, 2, 0);
        grid.addWidget(self.val_type, 2, 1)
        grid.addWidget(lbl_c, 3, 0);
        grid.addWidget(self.val_conf, 3, 1)
        card_layout.addLayout(grid)
        right_layout.addWidget(info_card)

        right_layout.addStretch()

        self.btn_upload_img = QPushButton("📂 TẢI ẢNH LÊN QUÉT")
        self.btn_upload_img.clicked.connect(self.upload_and_scan_image)
        right_layout.addWidget(self.btn_upload_img)

        self.btn_power_cam = QPushButton("MỞ CAMERA MÁY TÍNH")
        self.btn_power_cam.clicked.connect(self.toggle_camera)
        right_layout.addWidget(self.btn_power_cam)

        self.btn_manual_scan = QPushButton("📸 QUÉT BIỂN SỐ CAMERA (THỦ CÔNG)")
        self.btn_manual_scan.setEnabled(False)
        self.btn_manual_scan.clicked.connect(self.trigger_manual_ai)
        right_layout.addWidget(self.btn_manual_scan)

        self.btn_auto_toggle = QPushButton("🤖 BẬT TỰ ĐỘNG QUÉT BIỂN SỐ")
        self.btn_auto_toggle.setEnabled(False)
        self.btn_auto_toggle.clicked.connect(self.toggle_auto_scan)
        right_layout.addWidget(self.btn_auto_toggle)

        self.lbl_status = QLabel("Trạng thái: Hệ thống sẵn sàng")
        self.lbl_status.setStyleSheet("color: #7f8c8d; font-style: italic; font-size: 11px;")
        right_layout.addWidget(self.lbl_status)

        main_layout.addLayout(right_layout)

    def upload_and_scan_image(self):
        if self.cap is not None:
            self.toggle_camera()

        file_path, _ = QFileDialog.getOpenFileName(
            self, "Chọn file ảnh xe chứa biển số", "", "Image Files (*.png *.jpg *.jpeg *.bmp *.webp)"
        )

        if file_path:
            file_bytes = np.fromfile(file_path, dtype=np.uint8)
            frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

            if frame is not None:
                self.current_frame = frame

                # Hiển thị ảnh tĩnh lên khung Preview
                rgb_img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb_img.shape
                qt_img = QImage(rgb_img.data, w, h, ch * w, QImage.Format.Format_RGB888)
                pixmap = QPixmap.fromImage(qt_img).scaled(self.camera_label.width(), self.camera_label.height(),
                                                          Qt.AspectRatioMode.KeepAspectRatio)
                self.camera_label.setPixmap(pixmap)

                self.lbl_status.setText("Trạng thái: Đang phân tích ảnh vừa tải lên...")
                self.ai_worker.set_frame(self.current_frame)
                self.ai_worker.start()
            else:
                self.lbl_status.setText("Trạng thái: Lỗi không thể đọc file ảnh.")

    def toggle_camera(self):
        if self.cap is None:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                self.lbl_status.setText("Trạng thái: Lỗi kết nối Webcam!")
                self.cap = None
                return
            self.camera_timer.start(33)
            self.btn_power_cam.setText("ĐÓNG CAMERA")
            self.btn_power_cam.setStyleSheet(
                "background-color: #f5b7b1; color: #78281f; font-weight: bold; border-radius: 8px;")
            self.btn_manual_scan.setEnabled(True)
            self.btn_auto_toggle.setEnabled(True)
            self.lbl_status.setText("Trạng thái: Camera đang truyền luồng trực tiếp...")
        else:
            self.camera_timer.stop()
            if self.auto_scan_enabled:
                self.toggle_auto_scan()
            self.cap.release()
            self.cap = None
            self.camera_label.setText("CAMERA CHƯA KÍCH HOẠT VÀ CHƯA TẢI ẢNH")
            self.camera_label.setStyleSheet(
                "background-color: #ffffff; border: 2px dashed #a2c2e8; border-radius: 12px; color: #7f8c8d; font-size: 16px; font-weight: bold;")
            self.btn_power_cam.setText("MỞ CAMERA MÁY TÍNH")
            self.btn_power_cam.setStyleSheet(
                "background-color: #a2c2e8; color: #1a5276; font-weight: bold; border-radius: 8px;")
            self.btn_manual_scan.setEnabled(False)
            self.btn_auto_toggle.setEnabled(False)
            self.lbl_status.setText("Trạng thái: Đã ngắt camera.")

    def update_camera_frame(self):
        ret, frame = self.cap.read()
        if ret:
            self.current_frame = frame
            rgb_img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_img.shape
            qt_img = QImage(rgb_img.data, w, h, ch * w, QImage.Format.Format_RGB888)
            pixmap = QPixmap.fromImage(qt_img).scaled(self.camera_label.width(), self.camera_label.height(),
                                                      Qt.AspectRatioMode.KeepAspectRatio)
            self.camera_label.setPixmap(pixmap)

    def toggle_auto_scan(self):
        if not self.auto_scan_enabled:
            self.auto_scan_enabled = True
            self.auto_scan_timer.start(2000)
            self.btn_manual_scan.setEnabled(False)
            self.btn_auto_toggle.setText("🛑 TẮT TỰ ĐỘNG QUÉT")
            self.btn_auto_toggle.setStyleSheet(
                "background-color: #f9e79f; color: #7d6608; font-weight: bold; border-radius: 8px;")
            self.lbl_status.setText("Trạng thái: Đang tự động quét biển số ngầm liên tục...")
        else:
            self.auto_scan_enabled = False
            self.auto_scan_timer.stop()
            self.btn_manual_scan.setEnabled(True)
            self.btn_auto_toggle.setText("🤖 BẬT TỰ ĐỘNG QUÉT BIỂN SỐ")
            self.btn_auto_toggle.setStyleSheet(
                "background-color: #a2c2e8; color: #1a5276; font-weight: bold; border-radius: 8px;")
            self.lbl_status.setText("Trạng thái: Đã tắt chế độ tự động.")

    def trigger_manual_ai(self):
        if self.current_frame is not None:
            self.lbl_status.setText("Trạng thái: Đang quét thủ công...")
            self.ai_worker.set_frame(self.current_frame)
            self.ai_worker.start()

    def trigger_async_ai(self):
        if self.current_frame is not None and not self.ai_worker.isRunning():
            self.ai_worker.set_frame(self.current_frame)
            self.ai_worker.start()

    def display_ai_results(self, data):
        plate, conf, local, v_type = data
        self.val_plate.setText(plate)
        self.val_local.setText(local)
        self.val_type.setText(v_type)
        self.val_conf.setText(f"{conf} %" if conf > 0 else "---")
        if plate == "KHÔNG ĐỌC ĐƯỢC":
            self.lbl_status.setText("Trạng thái: Thất bại! Không tìm thấy ký tự biển số hợp lệ.")
        else:
            self.lbl_status.setText("Trạng thái: Đã cập nhật kết quả nhận diện mới nhất!")

        # Chỉ ghi log vào file nếu nhận diện thành công chữ
        if plate != "KHÔNG ĐỌC ĐƯỢC":
            current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with open(CSV_FILE, mode='a', newline='', encoding='utf-8-sig') as f:
                writer = csv.writer(f)
                writer.writerow([current_time, "PyQt6 Image Upload/Live", plate, f"{conf}%", local, v_type])

    def closeEvent(self, event):
        if self.cap is not None:
            self.cap.release()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ALPRDesktopApp()
    window.show()
    sys.exit(app.exec())  # <--- Đảm bảo dòng này kết thúc bằng .exec()
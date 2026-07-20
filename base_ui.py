# -*- coding: utf-8 -*-
import sys
import cv2
import torch
from PySide6.QtWidgets import (QMainWindow, QApplication, QFileDialog,
                              QMessageBox, QComboBox)
from PySide6.QtGui import QPixmap, QImage, Qt
from PySide6.QtCore import QTimer
from main_window_ui import Ui_MainWindow

def convert2QImage(img):
    """将numpy数组转换为QImage"""
    height, width, channel = img.shape
    return QImage(img.data, width, height, width * channel, QImage.Format.Format_RGB888)

class MainWindow(QMainWindow, Ui_MainWindow):
    def __init__(self):
        super().__init__()
        self.setupUi(self)
        
        # 初始化模型
        self.model = torch.hub.load("./", "custom", 
                                  path="runs/train/exp20/weights/best.pt", 
                                  source="local")
        
        # 初始化摄像头相关变量
        self.cap = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)
        
        # 初始化模式选择
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["本地检测", "摄像头检测"])
        self.statusBar().addPermanentWidget(self.mode_combo)
        self.mode_combo.currentTextChanged.connect(self.on_mode_changed)
        
        # 初始化当前模式
        self.current_mode = "本地检测"
        self.bind_slots()
        self.update_ui()

    def on_mode_changed(self, new_mode):
        """处理模式切换"""
        if new_mode == self.current_mode:
            return
        
        # 停止当前模式
        self.force_stop_current_mode()
        
        # 更新模式
        self.current_mode = new_mode
        self.update_ui()
        self.clear_display()

    def force_stop_current_mode(self):
        """强制停止当前模式的所有活动"""
        # 停止摄像头
        if self.cap and self.cap.isOpened():
            self.timer.stop()
            self.cap.release()
            self.cap = None
            cv2.destroyAllWindows()

    def update_ui(self):
        """更新界面元素"""
        if self.current_mode == "本地检测":
            self.dete.setText("选择图片")
        else:
            self.dete.setText("启动摄像头")

    def clear_display(self):
        """清空显示区域"""
        self.input.clear()
        self.output.clear()

    def update_frame(self):
        if self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                # 转换颜色空间并保存原始帧副本
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                original_frame = rgb_frame.copy()  # 保存原始帧
                
                # 进行推理并渲染结果
                results = self.model(rgb_frame)
                rendered_img = results.render()[0]  # 获取带检测框的图像
                
                # 显示原始帧和检测结果
                self.show_scaled_image(self.input, original_frame)
                self.show_scaled_image(self.output, rendered_img)

    def show_scaled_image(self, label, image):
        """显示图像（支持numpy数组和QPixmap）"""
        if isinstance(image, QPixmap):
            # 直接显示QPixmap
            pixmap = image.scaled(
                label.size(), 
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )
            label.setPixmap(pixmap)
        else:
            # 处理numpy数组
            qimage = convert2QImage(image)
            pixmap = QPixmap.fromImage(qimage).scaled(
                label.size(), 
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )
            label.setPixmap(pixmap)

    def toggle_camera(self):
        """切换摄像头状态"""
        if self.cap and self.cap.isOpened():
            self.stop_camera()
        else:
            self.start_camera()

    def start_camera(self):
        """启动摄像头"""
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            QMessageBox.warning(self, "错误", "无法打开摄像头")
            return
        self.timer.start(30)
        self.dete.setText("停止摄像头")

    def stop_camera(self):
        """停止摄像头"""
        self.timer.stop()
        self.cap.release()
        self.cap = None
        self.dete.setText("启动摄像头")
        self.clear_display()

    def open_image(self):
        """处理本地图片"""
        self.force_stop_current_mode()
        
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择图片",
            "C:/Users/z1806/Desktop/yolov5-7.0 - 副本/datset5/images/train",
            "图片文件 (*.jpg *.jpeg *.png)"
        )
        
        if file_path:
            try:
                # 读取图片并保存原始副本
                img = cv2.imread(file_path)
                rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                original_img = rgb_img.copy()  # 保存原始图像
                
                # 进行推理并渲染结果
                results = self.model(rgb_img)
                rendered_img = results.render()[0]
                
                # 显示原始图片和检测结果
                self.show_scaled_image(self.input, original_img)
                self.show_scaled_image(self.output, rendered_img)
                
            except Exception as e:
                QMessageBox.critical(self, "错误", f"检测失败: {str(e)}")
                self.clear_display()

    def bind_slots(self):
        """绑定信号槽"""
        self.dete.clicked.connect(self.handle_detection)

    def handle_detection(self):
        """统一处理检测操作"""
        if self.current_mode == "本地检测":
            self.open_image()
        else:
            self.toggle_camera()

    def closeEvent(self, event):
        """窗口关闭事件"""
        self.force_stop_current_mode()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
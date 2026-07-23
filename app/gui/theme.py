"""Dark-mode Qt stylesheet applied to the whole application."""

DARK_STYLESHEET = """
QWidget {
    background-color: #1e1f22;
    color: #e6e6e6;
    font-family: 'Segoe UI', sans-serif;
    font-size: 10.5pt;
}
QMainWindow {
    background-color: #1e1f22;
}
QPushButton {
    background-color: #2b2d31;
    border: 1px solid #3f4147;
    border-radius: 4px;
    padding: 6px 14px;
}
QPushButton:hover {
    background-color: #35373c;
}
QPushButton:pressed {
    background-color: #26282c;
}
QPushButton:disabled {
    color: #6b6d70;
    background-color: #232427;
    border-color: #2c2d30;
}
QListWidget, QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTextEdit {
    background-color: #2b2d31;
    border: 1px solid #3f4147;
    border-radius: 4px;
    padding: 4px;
    selection-background-color: #3d6fb4;
}
QListWidget::item {
    padding: 3px;
}
QListWidget::item:selected {
    background-color: #3d6fb4;
    color: #ffffff;
}
QProgressBar {
    background-color: #2b2d31;
    border: 1px solid #3f4147;
    border-radius: 4px;
    text-align: center;
    height: 18px;
}
QProgressBar::chunk {
    background-color: #3d8f5b;
    border-radius: 4px;
}
QLabel#dropArea {
    border: 2px dashed #4a4c52;
    border-radius: 8px;
    color: #9a9c9f;
    padding: 14px;
}
QSplitter::handle {
    background-color: #3f4147;
}
QMenuBar {
    background-color: #2b2d31;
    color: #e6e6e6;
}
QMenu {
    background-color: #2b2d31;
    color: #e6e6e6;
    border: 1px solid #3f4147;
}
QMenu::item:selected {
    background-color: #3d6fb4;
}
QSlider::groove:horizontal {
    background: #3f4147;
    height: 4px;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #3d6fb4;
    width: 12px;
    margin: -5px 0;
    border-radius: 6px;
}
QScrollBar:vertical {
    background: #1e1f22;
    width: 12px;
}
QScrollBar::handle:vertical {
    background: #3f4147;
    border-radius: 5px;
    min-height: 24px;
}
"""

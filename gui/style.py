"""Colors and spacing for the image workspace and its controls."""

from PyQt5.QtGui import QColor, QPalette

# Image comparison is primary, parameters are secondary, and metrics sit below
# the images. Import is the main action. The 4/8/12/16/24 px spacing steps and
# a consistent neutral palette keep the controls quiet around the image.
WINDOW = "#181b20"
PANEL = "#22262c"
WELL = "#111418"
CONTROL = "#2b3037"
BORDER = "#3a414b"
TEXT = "#edf0f4"
SECONDARY = "#c8cfd8"
MUTED = "#a1adbc"
ACCENT = "#ffbe79"
INK = "#23190e"


def palette() -> QPalette:
    result = QPalette()
    colors = {
        QPalette.Window: WINDOW, QPalette.WindowText: TEXT, QPalette.Base: WELL,
        QPalette.AlternateBase: PANEL, QPalette.Text: TEXT, QPalette.Button: CONTROL,
        QPalette.ButtonText: TEXT, QPalette.ToolTipBase: CONTROL, QPalette.ToolTipText: TEXT,
        QPalette.Highlight: ACCENT, QPalette.HighlightedText: INK,
        QPalette.PlaceholderText: MUTED,
    }
    for role, color in colors.items():
        result.setColor(role, QColor(color))
    result.setColor(QPalette.Disabled, QPalette.Text, QColor(MUTED))
    result.setColor(QPalette.Disabled, QPalette.ButtonText, QColor(MUTED))
    return result


STYLESHEET = f"""
QMainWindow, QDialog, QWidget#workspace {{ background: {WINDOW}; color: {TEXT}; }}
QLabel {{ color: {TEXT}; }}
QLabel[muted="true"] {{ color: {MUTED}; }}
QLabel#title {{ font-size: 22px; font-weight: 700; }}
QLabel#subtitle {{ font-size: 12px; color: {MUTED}; }}
QLabel[section="true"] {{ font-size: 14px; font-weight: 700; }}
QLabel[group="true"] {{ color: {SECONDARY}; font-weight: 700; padding-top: 4px; }}
QLabel[metricName="true"] {{ color: {MUTED}; font-size: 12px; }}
QLabel[metricValue="true"] {{ color: {TEXT}; font-size: 18px; font-weight: 700; }}
QFrame[panel="true"] {{ background: {PANEL}; border-radius: 8px; }}
QWidget#parameterBody, QScrollArea {{ background: {PANEL}; border: none; }}
QFrame#stage {{ background: {PANEL}; border-radius: 8px; }}
QPushButton, QToolButton, QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {{
    border: 1px solid {BORDER}; border-radius: 5px; background: {CONTROL}; color: {TEXT};
    padding: 4px 10px; min-height: 23px;
}}
QPushButton:hover, QToolButton:hover, QComboBox:hover {{ background: {BORDER}; }}
QPushButton:focus, QToolButton:focus, QComboBox:focus, QAbstractSpinBox:focus, QLineEdit:focus {{ border-color: {ACCENT}; }}
QPushButton:disabled, QToolButton:disabled, QComboBox:disabled, QAbstractSpinBox:disabled {{
    color: #919aa6; background: {PANEL};
}}
QPushButton[primary="true"] {{ color: {INK}; background: {ACCENT}; border-color: {ACCENT}; font-weight: 700; }}
QPushButton[primary="true"]:hover {{ background: #ffd2a2; }}
QPushButton[primary="true"]:pressed {{ background: #e7aa68; }}
QToolButton:checked {{ background: #413429; border-color: #936e48; color: #ffd4a8; }}
QAbstractSpinBox {{ padding: 2px 4px; min-height: 20px; background: {WELL}; }}
QComboBox QAbstractItemView {{ background: {CONTROL}; selection-background-color: {ACCENT}; selection-color: {INK}; }}
QListWidget {{ border: 0; background: {PANEL}; outline: none; padding: 0 4px; }}
QListWidget::item {{ padding: 4px 6px; border: 1px solid transparent; border-radius: 5px; color: {SECONDARY}; }}
QListWidget::item:alternate {{ background: {PANEL}; }}
QListWidget::item:hover {{ background: {CONTROL}; }}
QListWidget::item:selected {{ background: #3e332b; border-color: #8e6d4c; color: #ffd6ae; }}
QTabBar::tab {{ background: transparent; color: {SECONDARY}; padding: 8px 10px; border-bottom: 2px solid transparent; }}
QTabBar::tab:selected {{ color: {TEXT}; border-bottom: 2px solid {ACCENT}; font-weight: 700; }}
QTabBar::tab:hover {{ background: {CONTROL}; }}
QTabBar::tab:disabled {{ color: #788391; }}
QSlider::groove:horizontal {{ height: 4px; border-radius: 2px; background: {BORDER}; }}
QSlider::sub-page:horizontal {{ background: #896444; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {ACCENT}; width: 13px; margin: -5px 0; border-radius: 6px; }}
QSlider::handle:horizontal:disabled {{ background: {MUTED}; }}
QProgressBar {{ border: none; border-radius: 2px; background: {CONTROL}; color: transparent; max-height: 4px; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 2px; }}
QMenuBar, QMenu, QStatusBar {{ background: {WINDOW}; color: {SECONDARY}; }}
QMenuBar::item:selected, QMenu::item:selected {{ background: {CONTROL}; color: {TEXT}; }}
QMenu::item:disabled {{ color: #838e9c; }}
QMenu::item {{ padding: 5px 24px 5px 16px; }}
QStatusBar::item {{ border: none; }}
QToolTip {{ background: {CONTROL}; color: {TEXT}; border: 1px solid {BORDER}; padding: 4px; }}
QSplitter::handle {{ background: {WINDOW}; }}
QScrollBar:vertical {{ width: 8px; background: {PANEL}; margin: 0; }}
QScrollBar::handle:vertical {{ background: #525c68; border-radius: 4px; min-height: 30px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
"""

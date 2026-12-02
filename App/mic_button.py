"""
mic_button.py — плаваюча кнопка мікрофона й іконка застосунку в системному треї
(PySide6).

MicButton: червоний кружок 48 px з білим мікрофоном, завжди поверх усіх вікон,
не забирає фокус клавіатури (текст диктовки друкується в поле, яке було
активним). Неактивний кружок приглушений, під час запису — повна яскравість.
Кружок можна перетягувати мишею: рух більше DRAG_THRESHOLD_PX кліком
не вважається. Стартова позиція — посередині екрана.

TrayIcon: іконка в треї. Лівий клік ховає / показує MicButton. Правий клік
відкриває меню: «Вимкнути хоткеї» (з галочкою), «Сховати / Показати
мікрофон», «Вихід».

Іконки малює QPainter — жодних файлів-картинок для PyInstaller.

Потокобезпека: MicButton.set_active() можна викликати з будь-якого потоку
(він лише emit()-ить Qt-сигнал). Сигнали clicked, hotkeys_enabled_changed
і quit_requested випускаються в GUI-потоці.
"""
from __future__ import annotations

from PySide6.QtCore import QPoint, QRectF, Qt, Signal
from PySide6.QtGui import QAction, QColor, QGuiApplication, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QMenu, QSystemTrayIcon, QWidget

BUTTON_SIZE = 48
TRAY_ICON_SIZE = 32
MIC_ICON_SIZE = 22
DRAG_THRESHOLD_PX = 4
IDLE_OPACITY = 0.55
RED = QColor("#ef5b5b")
WHITE = QColor("#ffffff")


def _paint_mic_icon(painter: QPainter, rect: QRectF, size: float) -> None:
    """Малює білий мікрофон у viewBox 24×24, відцентрований у rect."""
    painter.save()
    painter.translate(rect.center())
    painter.scale(size / 24.0, size / 24.0)
    painter.translate(-12, -12)

    pen = QPen(WHITE, 2)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    painter.setPen(pen)
    painter.setBrush(WHITE)
    painter.drawRoundedRect(QRectF(9, 3, 6, 11), 3, 3)       # капсула мікрофона

    painter.setBrush(Qt.BrushStyle.NoBrush)
    cradle = QPainterPath()
    cradle.moveTo(5, 11)
    cradle.arcTo(QRectF(5, 4, 14, 14), 180, 180)             # нижня півдуга
    painter.drawPath(cradle)
    painter.drawLine(12, 18, 12, 21)                          # ніжка
    painter.restore()


def _make_tray_icon() -> QIcon:
    pixmap = QPixmap(TRAY_ICON_SIZE, TRAY_ICON_SIZE)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(RED)
    painter.drawEllipse(QRectF(pixmap.rect()))
    _paint_mic_icon(painter, QRectF(pixmap.rect()), TRAY_ICON_SIZE * 0.7)
    painter.end()
    return QIcon(pixmap)


class MicButton(QWidget):
    clicked = Signal()
    _active_signal = Signal(bool)

    def __init__(self) -> None:
        super().__init__()
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setFixedSize(BUTTON_SIZE, BUTTON_SIZE)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Мікрофон: клік — почати або зупинити запис")
        self.setAccessibleName("Кнопка мікрофона")

        self._recording = False
        self._press_cursor_pos: QPoint | None = None     # None — кнопку не тримають
        self._press_window_pos = QPoint()
        self._dragged = False

        self._active_signal.connect(self._apply_active)
        self._move_to_screen_center()

    def set_active(self, active: bool) -> None:
        """True — іде запис (яскравий), False — неактивний (приглушений)."""
        self._active_signal.emit(active)

    def _apply_active(self, active: bool) -> None:
        if active != self._recording:
            self._recording = active
            self.update()

    def _move_to_screen_center(self) -> None:
        screen = QGuiApplication.primaryScreen().availableGeometry()
        self.move(screen.center().x() - self.width() // 2,
                  screen.center().y() - self.height() // 2)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setOpacity(1.0 if self._recording else IDLE_OPACITY)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(RED)
        painter.drawEllipse(QRectF(self.rect()))
        _paint_mic_icon(painter, QRectF(self.rect()), MIC_ICON_SIZE)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._press_cursor_pos = event.globalPosition().toPoint()
            self._press_window_pos = self.pos()
            self._dragged = False

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._press_cursor_pos is None:
            return
        delta = event.globalPosition().toPoint() - self._press_cursor_pos
        if not self._dragged and delta.manhattanLength() < DRAG_THRESHOLD_PX:
            return
        self._dragged = True
        self.move(self._press_window_pos + delta)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton or self._press_cursor_pos is None:
            return
        was_click = not self._dragged
        self._press_cursor_pos = None
        if was_click:
            self.clicked.emit()


class TrayIcon(QSystemTrayIcon):
    hotkeys_enabled_changed = Signal(bool)    # True — хоткеї ввімкнені
    quit_requested = Signal()

    def __init__(self, mic_button: MicButton) -> None:
        super().__init__(_make_tray_icon())
        self._mic_button = mic_button
        self.setToolTip("VoiceToText")

        self._menu = QMenu()
        self._hotkeys_action = QAction("Вимкнути хоткеї", self._menu)
        self._hotkeys_action.setCheckable(True)
        self._hotkeys_action.toggled.connect(self._on_hotkeys_action_toggled)
        self._visibility_action = QAction(self._menu)
        self._visibility_action.triggered.connect(self.toggle_mic_visible)
        quit_action = QAction("Вихід", self._menu)
        quit_action.triggered.connect(self.quit_requested)
        self._menu.addAction(self._hotkeys_action)
        self._menu.addAction(self._visibility_action)
        self._menu.addSeparator()
        self._menu.addAction(quit_action)
        self._menu.aboutToShow.connect(self._refresh_visibility_text)
        self.setContextMenu(self._menu)

        self.activated.connect(self._on_activated)

    def toggle_mic_visible(self) -> None:
        self._mic_button.setVisible(not self._mic_button.isVisible())

    def _refresh_visibility_text(self) -> None:
        self._visibility_action.setText(
            "Сховати мікрофон" if self._mic_button.isVisible() else "Показати мікрофон")

    def _on_hotkeys_action_toggled(self, hotkeys_disabled: bool) -> None:
        self.hotkeys_enabled_changed.emit(not hotkeys_disabled)

    def _on_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason == QSystemTrayIcon.ActivationReason.Trigger:    # лівий клік
            self.toggle_mic_visible()

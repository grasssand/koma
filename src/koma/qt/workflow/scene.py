"""工作流单链画布；只发送编辑意图，定义和撤销命令由编辑器管理。"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QFont,
    QFontMetricsF,
    QPainter,
    QPainterPath,
    QPainterPathStroker,
    QPalette,
    QPen,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QApplication,
    QGraphicsItem,
    QGraphicsObject,
    QGraphicsPathItem,
    QGraphicsScene,
    QGraphicsView,
    QMenu,
    QStyle,
    QWidget,
)

from koma.core.workflow.model import WorkflowDefinition, WorkflowNode

_NODE_MIME = "application/x-koma-node"
_INTERNAL_KINDS = {"scan_clean", "rename", "convert", "dedupe", "bind"}
_NODE_TITLES = {
    "input": "输入文件夹",
    "scan_clean": "扫描清理",
    "rename": "重命名",
    "convert": "格式转换",
    "dedupe": "归档查重",
    "bind": "合集装订",
    "output": "结果文件夹",
}
_NODE_ICONS = {
    "input": QStyle.StandardPixmap.SP_DirOpenIcon,
    "scan_clean": QStyle.StandardPixmap.SP_DialogApplyButton,
    "rename": QStyle.StandardPixmap.SP_FileDialogDetailedView,
    "convert": QStyle.StandardPixmap.SP_BrowserReload,
    "dedupe": QStyle.StandardPixmap.SP_FileDialogContentsView,
    "bind": QStyle.StandardPixmap.SP_DirIcon,
    "output": QStyle.StandardPixmap.SP_DialogSaveButton,
}
_STATE_TITLES = {
    "pending": "待执行",
    "queued": "排队中",
    "running": "执行中",
    "waiting_review": "等待审核",
    "cancelling": "取消中，等待安全结束",
    "succeeded": "已完成",
    "partial": "部分失败",
    "failed": "失败",
    "cancelled": "已取消",
    "skipped": "已跳过",
}


def _node_summary(node: WorkflowNode) -> tuple[str, ...]:
    """卡片只持有显示快照，不修改或持有可变参数字典。"""
    params = node.params
    if node.kind == "input":
        mode = (
            "展开归档为目录（保留成员层级）"
            if params.get("archive_mode") == "extract"
            else "归档作为普通文件保留"
        )
        return (
            params.get("path") or "未选择输入文件夹",
            mode,
            "仅操作独立副本，源文件不变",
        )
    if node.kind == "output":
        return (
            params.get("parent_dir") or "未选择结果父目录",
            "每次运行生成独立结果子目录",
        )
    if node.kind == "scan_clean":
        detections = []
        if params.get("enable_ad_scan"):
            detections.append("二维码")
        if params.get("enable_custom_ad_scan"):
            detections.append("自定义图库")
        archive = "普通目录"
        if params.get("enable_archive_scan"):
            archive = (
                f"包含归档 · 重打包 {params.get('pack_format', 'zip').upper()}"
                if params.get("repack", True)
                else "包含归档 · 清理后输出目录"
            )
        return (
            "自动清理候选副本"
            if params.get("cleanup_policy") == "auto"
            else "预览确认后清理副本",
            "杂项清理；广告：" + ("、".join(detections) or "关闭"),
            archive,
        )
    if node.kind == "rename":
        return (
            f"前缀：{params.get('prefix') or '（无）'}",
            f"起始编号：{params.get('start_index', 0)}",
            " · ".join(
                (
                    "包含归档" if params.get("enable_archive_scan") else "普通目录",
                    "导出 CSV" if params.get("export_csv") else "不导出 CSV",
                )
            ),
        )
    if node.kind == "convert":
        quality = (
            "无损" if params.get("lossless") else f"质量 {params.get('quality', '')}"
        )
        return (
            f"{params.get('format', '').upper()} · {quality}",
            "跳过广告（删除对应副本）" if params.get("skip_ads") else "保留广告",
            "保留未转换的元数据和非图片文件",
        )
    if node.kind == "dedupe":
        cover = params.get("mode") == "cover"
        return (
            "封面相似度" if cover else "文件名匹配",
            "保留最新，删除其余副本"
            if params.get("policy") == "keep_newest"
            else "手动审核待删除副本",
            f"相似度阈值：{params.get('threshold', 85)}%"
            if cover
            else "按源文件时间判断新旧",
        )
    if node.kind == "bind":
        items = params.get("items", [])
        return (
            f"前缀：{params.get('prefix') or '（无）'}；起始 {params.get('start_index', 0)}",
            f"指定 {len(items)} 项输入" if items else "默认递归自然排序输入",
            "仅保留图片，舍弃非图片内容",
        )
    return ()


def _link_path(start: QPointF, end: QPointF) -> QPainterPath:
    reach = max(50.0, abs(end.x() - start.x()) / 2.0)
    path = QPainterPath(start)
    path.cubicTo(start + QPointF(reach, 0), end - QPointF(reach, 0), end)
    return path


class _Port(QGraphicsObject):
    """真实可命中的子图元；鼠标连线由场景统一处理。"""

    def __init__(self, card: _NodeCard, output: bool) -> None:
        super().__init__(card)
        self.card = card
        self.output = output
        self.highlighted = False
        self.setPos(card.WIDTH if output else 0, card.HEIGHT / 2)
        self.setZValue(3)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.setToolTip(
            "从此处拖到另一内部节点的输入端，将其移到本步骤之后"
            if output
            else "输入端口"
        )

    def boundingRect(self) -> QRectF:
        return QRectF(-10, -10, 20, 20)

    def shape(self) -> QPainterPath:
        path = QPainterPath()
        path.addEllipse(QRectF(-9, -9, 18, 18))
        return path

    def paint(self, painter: QPainter, option, widget=None) -> None:
        palette = self.scene().palette()
        color = palette.color(
            QPalette.ColorRole.Highlight
            if self.highlighted or self.card.isSelected()
            else QPalette.ColorRole.Mid
        )
        painter.setPen(QPen(color, 2))
        painter.setBrush(
            palette.brush(
                QPalette.ColorRole.Highlight
                if self.output or self.highlighted
                else QPalette.ColorRole.Base
            )
        )
        painter.drawEllipse(QRectF(-6, -6, 12, 12))


class _NodeCard(QGraphicsObject):
    WIDTH = 220.0
    HEIGHT = 140.0

    def __init__(self, node: WorkflowNode, index: int) -> None:
        super().__init__()
        self.node_id = node.id
        self.kind = node.kind
        self.index = index
        self.state = "pending"
        self._summary = _node_summary(node)
        self._model_position = QPointF(*node.position)
        self._press_position: QPointF | None = None
        self._icon = QApplication.style().standardIcon(_NODE_ICONS[node.kind])
        self.setFlags(
            QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
            | QGraphicsItem.GraphicsItemFlag.ItemIsMovable
            | QGraphicsItem.GraphicsItemFlag.ItemIsFocusable
            | QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges
        )
        self.setAcceptedMouseButtons(Qt.MouseButton.LeftButton)
        self.setZValue(1)
        self.setPos(self._model_position)
        self.input_port = None if node.kind == "input" else _Port(self, False)
        self.output_port = None if node.kind == "output" else _Port(self, True)
        self.setToolTip("\n".join((_NODE_TITLES[node.kind], *self._summary)))

    def boundingRect(self) -> QRectF:
        return QRectF(-2, -2, self.WIDTH + 4, self.HEIGHT + 4)

    def shape(self) -> QPainterPath:
        path = QPainterPath()
        path.addRoundedRect(QRectF(0, 0, self.WIDTH, self.HEIGHT), 6, 6)
        return path

    def paint(self, painter: QPainter, option, widget=None) -> None:
        palette = self.scene().palette()
        active = self.state in {"running", "waiting_review", "cancelling"}
        accent = palette.color(QPalette.ColorRole.Highlight)
        text = palette.color(QPalette.ColorRole.Text)
        border = (
            accent
            if self.isSelected() or active
            else palette.color(QPalette.ColorRole.Mid)
        )
        painter.save()
        painter.setPen(QPen(border, 2 if self.isSelected() else 1))
        painter.setBrush(palette.brush(QPalette.ColorRole.Base))
        painter.drawRoundedRect(QRectF(0, 0, self.WIDTH, self.HEIGHT), 6, 6)
        self._icon.paint(painter, QRectF(14, 14, 20, 20).toRect())
        title_font = QFont(painter.font())
        title_font.setBold(True)
        painter.setFont(title_font)
        painter.setPen(text)
        title = f"{self.index + 1} · {_NODE_TITLES[self.kind]}"
        painter.drawText(
            QRectF(43, 10, 164, 28),
            Qt.AlignmentFlag.AlignVCenter,
            QFontMetricsF(title_font).elidedText(
                title, Qt.TextElideMode.ElideRight, 164
            ),
        )
        title_font.setBold(False)
        painter.setFont(title_font)
        metrics = QFontMetricsF(title_font)
        for line, summary in enumerate(self._summary):
            painter.drawText(
                QRectF(13, 45 + line * 20, 194, 20),
                Qt.AlignmentFlag.AlignVCenter,
                metrics.elidedText(summary, Qt.TextElideMode.ElideRight, 194),
            )
        painter.setPen(QPen(palette.color(QPalette.ColorRole.Mid), 1))
        painter.drawLine(QPointF(13, 110), QPointF(207, 110))
        painter.setPen(QPen(accent if active else text, 1.7))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        if self.state == "succeeded":
            painter.drawPolyline(
                QPolygonF([QPointF(15, 124), QPointF(19, 128), QPointF(26, 119)])
            )
        elif self.state in {"failed", "partial"}:
            painter.drawLine(QPointF(16, 120), QPointF(25, 129))
            painter.drawLine(QPointF(25, 120), QPointF(16, 129))
        elif self.state == "waiting_review":
            painter.drawLine(QPointF(17, 119), QPointF(17, 129))
            painter.drawLine(QPointF(23, 119), QPointF(23, 129))
        else:
            painter.drawEllipse(QRectF(16, 120, 9, 9))
            if self.state in {"cancelled", "cancelling", "skipped"}:
                painter.drawLine(QPointF(16, 129), QPointF(25, 120))
        painter.drawText(
            QRectF(34, 113, 173, 23),
            Qt.AlignmentFlag.AlignVCenter,
            metrics.elidedText(
                _STATE_TITLES.get(self.state, self.state),
                Qt.TextElideMode.ElideRight,
                173,
            ),
        )
        painter.restore()

    def itemChange(self, change, value):
        result = super().itemChange(change, value)
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged:
            scene = self.scene()
            if isinstance(scene, WorkflowScene):
                scene._update_edges(self.node_id)
        elif change == QGraphicsItem.GraphicsItemChange.ItemSelectedHasChanged:
            self.update()
            for port in (self.input_port, self.output_port):
                if port is not None:
                    port.update()
        return result

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._press_position = QPointF(self.pos())
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        super().mouseReleaseEvent(event)
        start = self._press_position
        self._press_position = None
        scene = self.scene()
        if (
            event.button() == Qt.MouseButton.LeftButton
            and start is not None
            and start != self.pos()
            and isinstance(scene, WorkflowScene)
        ):
            scene._update_scene_rect()
            scene._queue_edit(
                scene.move_requested, self.node_id, (self.pos().x(), self.pos().y())
            )

    def contextMenuEvent(self, event) -> None:
        scene = self.scene()
        if (
            not isinstance(scene, WorkflowScene)
            or scene._locked
            or self.kind not in _INTERNAL_KINDS
        ):
            event.accept()
            return
        scene.select_node(self.node_id)
        menu = QMenu(event.widget())
        style = QApplication.style()
        up = menu.addAction(
            style.standardIcon(QStyle.StandardPixmap.SP_ArrowUp), "上移"
        )
        down = menu.addAction(
            style.standardIcon(QStyle.StandardPixmap.SP_ArrowDown), "下移"
        )
        up.setEnabled(self.index > 1)
        down.setEnabled(self.index < len(scene._node_order) - 2)
        menu.addSeparator()
        duplicate = menu.addAction("复制节点")
        delete = menu.addAction("删除节点")
        chosen = menu.exec(event.screenPos())
        if chosen == up:
            scene._queue_edit(scene.order_requested, self.node_id, -1)
        elif chosen == down:
            scene._queue_edit(scene.order_requested, self.node_id, 1)
        elif chosen == duplicate:
            scene._queue_edit(scene.duplicate_requested, self.node_id)
        elif chosen == delete:
            scene._queue_edit(scene.delete_requested, self.node_id)
        event.accept()


class _Edge(QGraphicsPathItem):
    """边仅对应数组中的相邻步骤，扩大命中区以便拖入模块。"""

    def __init__(self, source: _NodeCard, target: _NodeCard) -> None:
        super().__init__()
        self.source = source
        self.target = target
        self.highlighted = False
        self.setZValue(-1)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.setToolTip("拖入模块，插入这两个步骤之间")
        self.update_path()

    def update_path(self) -> None:
        self.setPath(
            _link_path(
                self.source.output_port.scenePos(), self.target.input_port.scenePos()
            )
        )

    def boundingRect(self) -> QRectF:
        return self.path().boundingRect().adjusted(-9, -9, 9, 9)

    def shape(self) -> QPainterPath:
        stroker = QPainterPathStroker()
        stroker.setWidth(16)
        return stroker.createStroke(self.path())

    def paint(self, painter: QPainter, option, widget=None) -> None:
        palette = self.scene().palette()
        color = palette.color(
            QPalette.ColorRole.Highlight if self.highlighted else QPalette.ColorRole.Mid
        )
        painter.setPen(QPen(color, 3 if self.highlighted else 2))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(self.path())
        end = self.path().currentPosition()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        painter.drawPolygon(
            QPolygonF(
                [
                    end - QPointF(8, 0),
                    end - QPointF(15, 4),
                    end - QPointF(15, -4),
                ]
            )
        )


class WorkflowScene(QGraphicsScene):
    """保留单链事实源；所有实际模型修改均交给父编辑器事务。"""

    insert_requested = Signal(str, object)
    reconnect_requested = Signal(str, str)
    move_requested = Signal(str, object)
    select_requested = Signal(str)
    delete_requested = Signal(str)
    duplicate_requested = Signal(str)
    order_requested = Signal(str, int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._cards: dict[str, _NodeCard] = {}
        self._edges: list[_Edge] = []
        self._node_order: list[str] = []
        self._selected_id: str | None = None
        self._definition_id: str | None = None
        self._states: dict[str, str] = {}
        self._locked = False
        self._selection_guard = False
        self._generation = 0
        self._connection_source: _Port | None = None
        self._connection_path: QGraphicsPathItem | None = None
        self._connection_target: _Port | None = None
        self._drop_edge: _Edge | None = None
        self.selectionChanged.connect(self._selection_changed)
        self._update_scene_rect()

    @property
    def selected_id(self) -> str | None:
        return self._selected_id

    def set_definition(self, definition: WorkflowDefinition) -> None:
        """按已保存的位置重画；不调整执行顺序或回写定义。"""
        previous = self._selected_id
        self._generation += 1
        self._cancel_connection()
        self._set_drop_edge(None)
        self._selection_guard = True
        try:
            self._cards.clear()
            self._edges.clear()
            self.clear()
            if self._definition_id != definition.id:
                self._states.clear()
                previous = None
            self._definition_id = definition.id
            self._node_order = [node.id for node in definition.nodes]
            self._states = {
                key: state
                for key, state in self._states.items()
                if key in self._node_order
            }
            for index, node in enumerate(definition.nodes):
                card = _NodeCard(node, index)
                card.state = self._states.get(node.id, "pending")
                card.setFlag(
                    QGraphicsItem.GraphicsItemFlag.ItemIsMovable, not self._locked
                )
                self.addItem(card)
                self._cards[node.id] = card
            for source_id, target_id in zip(
                self._node_order, self._node_order[1:], strict=False
            ):
                edge = _Edge(self._cards[source_id], self._cards[target_id])
                self.addItem(edge)
                self._edges.append(edge)
            self._selected_id = previous if previous in self._cards else None
            if self._selected_id is not None:
                self._cards[self._selected_id].setSelected(True)
        finally:
            self._selection_guard = False
        self._update_scene_rect()

    def set_state(self, node_id: str, state: str) -> None:
        card = self._cards.get(node_id)
        if card is not None:
            self._states[node_id] = state
            card.state = state
            card.update()

    def set_locked(self, locked: bool) -> None:
        self._locked = locked
        if locked:
            self._cancel_connection()
            self._set_drop_edge(None)
        for card in self._cards.values():
            card.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable, not locked)
            if locked:
                card._press_position = None
                card.setPos(card._model_position)
        self._update_scene_rect()

    def select_node(self, node_id: str) -> None:
        card = self._cards.get(node_id)
        if card is None:
            return
        self._selection_guard = True
        try:
            self.clearSelection()
            card.setSelected(True)
            card.setFocus()
        finally:
            self._selection_guard = False
        changed = self._selected_id != node_id
        self._selected_id = node_id
        if changed:
            self.select_requested.emit(node_id)

    def _selection_changed(self) -> None:
        if self._selection_guard:
            return
        cards = [item for item in self.selectedItems() if isinstance(item, _NodeCard)]
        selected = next(
            (card for card in cards if card.node_id != self._selected_id),
            cards[0] if cards else None,
        )
        if selected is None:
            self._selected_id = None
            return
        self.select_node(selected.node_id)

    def _queue_edit(self, signal, *args) -> None:
        """事件退出后才允许父命令重画，避免删除正在处理事件的卡片。"""
        generation = self._generation

        def deliver() -> None:
            if not self._locked and generation == self._generation:
                signal.emit(*args)

        QTimer.singleShot(0, self, deliver)

    def _update_edges(self, node_id: str) -> None:
        for edge in self._edges:
            if node_id in (edge.source.node_id, edge.target.node_id):
                edge.update_path()

    def _update_scene_rect(self) -> None:
        rect = self.itemsBoundingRect().adjusted(-96, -96, 96, 96)
        self.setSceneRect(rect.united(QRectF(-96, -96, 640, 360)))

    def _port_at(self, position: QPointF) -> _Port | None:
        return next(
            (item for item in self.items(position) if isinstance(item, _Port)), None
        )

    def _edge_at(self, position: QPointF) -> _Edge | None:
        for item in self.items(position):
            if isinstance(item, (_Port, _NodeCard)):
                return None
            if isinstance(item, _Edge):
                return item
        return None

    def _valid_target(self, source: _Port, target: _Port | None) -> bool:
        if (
            target is None
            or not source.output
            or target.output
            or source.card.kind == "output"
            or target.card.kind not in _INTERNAL_KINDS
            or source.card.node_id == target.card.node_id
        ):
            return False
        return not any(
            edge.source is source.card and edge.target is target.card
            for edge in self._edges
        )

    def _update_connection(self, position: QPointF) -> None:
        source = self._connection_source
        if source is None or self._connection_path is None:
            return
        target = self._port_at(position)
        if not self._valid_target(source, target):
            target = None
        if self._connection_target is not target:
            if self._connection_target is not None:
                self._connection_target.highlighted = False
                self._connection_target.update()
            self._connection_target = target
            if target is not None:
                target.highlighted = True
                target.update()
        self._connection_path.setPath(
            _link_path(source.scenePos(), target.scenePos() if target else position)
        )

    def _cancel_connection(self) -> None:
        for port in (self._connection_source, self._connection_target):
            if port is not None:
                port.highlighted = False
                port.update()
        self._connection_source = None
        self._connection_target = None
        if self._connection_path is not None:
            self.removeItem(self._connection_path)
            self._connection_path = None

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            port = self._port_at(event.scenePos())
            if port is not None:
                if not self._locked and port.output:
                    self._cancel_connection()
                    self._connection_source = port
                    port.highlighted = True
                    port.update()
                    self._connection_path = QGraphicsPathItem()
                    pen = QPen(self.palette().color(QPalette.ColorRole.Highlight), 2)
                    pen.setStyle(Qt.PenStyle.DashLine)
                    self._connection_path.setPen(pen)
                    self._connection_path.setAcceptedMouseButtons(
                        Qt.MouseButton.NoButton
                    )
                    self.addItem(self._connection_path)
                    self._update_connection(event.scenePos())
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._connection_source is not None:
            self._update_connection(event.scenePos())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._connection_source is not None:
            source = self._connection_source
            target = self._port_at(event.scenePos())
            pair = None
            if (
                event.button() == Qt.MouseButton.LeftButton
                and not self._locked
                and self._valid_target(source, target)
            ):
                pair = (source.card.node_id, target.card.node_id)
            self._cancel_connection()
            if pair is not None:
                self._queue_edit(self.reconnect_requested, *pair)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape and self._connection_source is not None:
            self._cancel_connection()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Delete:
            card = self._cards.get(self._selected_id)
            if not self._locked and card is not None and card.kind in _INTERNAL_KINDS:
                self._queue_edit(self.delete_requested, card.node_id)
            event.accept()
            return
        super().keyPressEvent(event)

    def _drag_kind(self, event) -> str | None:
        if self._locked or not event.mimeData().hasFormat(_NODE_MIME):
            return None
        try:
            kind = bytes(event.mimeData().data(_NODE_MIME)).decode("utf-8")
        except UnicodeDecodeError:
            return None
        return kind if kind in _INTERNAL_KINDS else None

    def _set_drop_edge(self, edge: _Edge | None) -> None:
        if self._drop_edge is edge:
            return
        if self._drop_edge is not None:
            self._drop_edge.highlighted = False
            self._drop_edge.update()
        self._drop_edge = edge
        if edge is not None:
            edge.highlighted = True
            edge.update()

    def dragEnterEvent(self, event) -> None:
        if self._drag_kind(event) is None:
            event.ignore()
            return
        event.setDropAction(Qt.DropAction.CopyAction)
        event.accept()

    def dragMoveEvent(self, event) -> None:
        if self._drag_kind(event) is None:
            self._set_drop_edge(None)
            event.ignore()
            return
        self._set_drop_edge(self._edge_at(event.scenePos()))
        event.setDropAction(Qt.DropAction.CopyAction)
        event.accept()

    def dragLeaveEvent(self, event) -> None:
        self._set_drop_edge(None)
        event.accept()

    def dropEvent(self, event) -> None:
        kind = self._drag_kind(event)
        edge = self._edge_at(event.scenePos()) if kind is not None else None
        after_id = edge.source.node_id if edge is not None else None
        self._set_drop_edge(None)
        if kind is None:
            event.ignore()
            return
        self._queue_edit(self.insert_requested, kind, after_id)
        event.setDropAction(Qt.DropAction.CopyAction)
        event.accept()

    def drawBackground(self, painter: QPainter, rect: QRectF) -> None:
        painter.fillRect(rect, self.palette().brush(QPalette.ColorRole.Window))


class WorkflowView(QGraphicsView):
    """原生画布交互：Ctrl 滚轮缩放、中键平移、F 适应。"""

    def __init__(
        self, scene: WorkflowScene | None = None, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.setScene(scene if scene is not None else WorkflowScene(self))
        self.setRenderHints(
            QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing
        )
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setViewportUpdateMode(
            QGraphicsView.ViewportUpdateMode.BoundingRectViewportUpdate
        )
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setAcceptDrops(True)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._pan_position = None
        self.setToolTip("Ctrl + 滚轮：缩放 25%–200%；中键：平移；F：适应全部节点")

    def fit_all(self) -> None:
        scene = self.scene()
        if scene is None or not scene.items():
            return
        self.fitInView(
            scene.itemsBoundingRect().adjusted(-24, -24, 24, 24),
            Qt.AspectRatioMode.KeepAspectRatio,
        )
        self._set_zoom(self.transform().m11())

    def _set_zoom(self, zoom: float) -> None:
        current = self.transform().m11()
        if current <= 0:
            return
        target = max(0.25, min(2.0, zoom))
        self.scale(target / current, target / current)

    def wheelEvent(self, event) -> None:
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            steps = event.angleDelta().y() / 120.0
            if steps == 0:
                steps = event.pixelDelta().y() / 120.0
            steps = max(-20.0, min(20.0, steps))
            self._set_zoom(self.transform().m11() * 1.15**steps)
            event.accept()
            return
        super().wheelEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.MiddleButton:
            scene = self.scene()
            if isinstance(scene, WorkflowScene):
                scene._cancel_connection()
            self._pan_position = event.position().toPoint()
            self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._pan_position is not None:
            position = event.position().toPoint()
            delta = position - self._pan_position
            self._pan_position = position
            self.horizontalScrollBar().setValue(
                self.horizontalScrollBar().value() - delta.x()
            )
            self.verticalScrollBar().setValue(
                self.verticalScrollBar().value() - delta.y()
            )
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if (
            event.button() == Qt.MouseButton.MiddleButton
            and self._pan_position is not None
        ):
            self._pan_position = None
            self.viewport().unsetCursor()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event) -> None:
        if (
            event.key() == Qt.Key.Key_F
            and event.modifiers() == Qt.KeyboardModifier.NoModifier
        ):
            self.fit_all()
            event.accept()
            return
        super().keyPressEvent(event)

    def focusOutEvent(self, event) -> None:
        self._pan_position = None
        self.viewport().unsetCursor()
        scene = self.scene()
        if isinstance(scene, WorkflowScene):
            scene._cancel_connection()
        super().focusOutEvent(event)

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() in {QEvent.Type.PaletteChange, QEvent.Type.StyleChange}:
            scene = self.scene()
            if scene is not None:
                scene.setPalette(QApplication.palette())
                scene.update()

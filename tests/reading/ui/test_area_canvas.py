import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image  # noqa: E402
from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtTest import QSignalSpy, QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QSpinBox  # noqa: E402

from vntts.ocr.regions import DialogRegion, default_dialog_region  # noqa: E402
from vntts.reading.areas import ReadingAreas  # noqa: E402
from vntts.reading.ui.area_canvas import ReadingAreaCanvas  # noqa: E402


class ReadingAreaCanvasTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.initial = ReadingAreas(
            DialogRegion(0.2, 0.6, 0.6, 0.2), DialogRegion(0.1, 0.1, 0.8, 0.8), True
        )
        self.canvas = self.create_canvas(self.initial)
        self.changed = QSignalSpy(self.canvas.changed)
        self.finished = QSignalSpy(self.canvas.editingFinished)

    def create_canvas(self, areas, image_size=(1600, 800)):
        canvas = ReadingAreaCanvas(Image.new("RGB", image_size, "white"), areas)
        self.addCleanup(canvas.deleteLater)
        self.addCleanup(canvas.close)
        canvas.resize(800, 400)
        canvas.show()
        self.app.processEvents()
        return canvas

    def drag(self, start, end):
        QTest.mousePress(self.canvas, Qt.MouseButton.LeftButton, pos=QPoint(*start))
        QTest.mouseRelease(self.canvas, Qt.MouseButton.LeftButton, pos=QPoint(*end))

    def test_paint_fits_frame_and_shades_only_outside_visible_areas(self):
        canvas = self.canvas
        canvas.resize(800, 600)

        def sample(x, y):
            pixmap = canvas.grab()
            return pixmap.toImage().pixelColor(QPoint(x, y) * pixmap.devicePixelRatio())

        self.assertEqual(sample(400, 200).name(), "#ffffff")
        self.assertLess(sample(400, 120).red(), 180)
        self.assertEqual(sample(400, 140).name(), "#ffd28a")
        canvas.set_scene_enabled(False)
        self.assertLess(sample(400, 200).red(), 180)
        self.assertEqual(sample(400, 340).name(), "#76e3f7")
        self.assertEqual(sample(400, 380).name(), "#ffffff")
        self.assertEqual(canvas.areas.dialogue, self.initial.dialogue)

    def test_click_selects_without_changing_bounds_including_overlapping_areas(self):
        selected = QSignalSpy(self.canvas.activeChanged)
        self.assertTrue(self.canvas.active_scene)
        self.drag((400, 280), (400, 280))
        self.assertFalse(self.canvas.active_scene)
        self.drag((400, 130), (400, 130))
        self.assertTrue(self.canvas.active_scene)
        self.assertEqual(selected.count(), 2)
        self.assertFalse(self.canvas.can_undo)
        self.assertEqual(self.changed.count(), 0)
        self.assertEqual(self.finished.count(), 0)

        dialogue = self.initial.dialogue
        canvas = self.create_canvas(ReadingAreas(dialogue, dialogue, True))
        for scene in (False, True):
            QTest.mouseClick(
                canvas,
                Qt.MouseButton.LeftButton,
                pos=canvas._tag(scene).center().toPoint(),
            )
            self.assertEqual(canvas.active_scene, scene)
            self.assertFalse(canvas.can_undo)

    def test_full_width_handles_remain_visible_and_draggable_at_frame_edges(self):
        canvas = self.create_canvas(ReadingAreas(default_dialog_region, None, False))
        pixmap = canvas.grab()
        image = pixmap.toImage()
        for x in (8, 792):
            for y in (272, 336, 392):
                position = QPoint(x, y) * pixmap.devicePixelRatio()
                self.assertEqual(image.pixelColor(position).name(), "#76e3f7")
        QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=QPoint(792, 392))
        QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=QPoint(712, 352))
        dialogue = canvas.areas.dialogue
        self.assertAlmostEqual(dialogue.width, 0.9)
        self.assertAlmostEqual(dialogue.height, default_dialog_region.height - 0.1)

    def test_scene_corner_and_edge_cannot_exclude_dialogue(self):
        self.drag((85, 45), (510, 300))
        scene = self.canvas.areas.scene
        self.assertTrue(scene.contains(self.initial.dialogue))
        self.assertAlmostEqual(scene.left, self.initial.dialogue.left)
        self.assertAlmostEqual(scene.top, self.initial.dialogue.top)
        self.drag((725, 290), (400, 290))
        scene = self.canvas.areas.scene
        self.assertTrue(scene.contains(self.initial.dialogue))
        self.assertAlmostEqual(scene.width, self.initial.dialogue.width)
        self.assertEqual(self.finished.count(), 2)

    def test_redraw_from_outside_scene_ignores_tiny_intersections(self):
        self.drag((400, 280), (400, 280))
        self.drag((20, 120), (81, 180))
        self.assertEqual(self.initial, self.canvas.areas)
        self.assertFalse(self.canvas.can_undo)

    def test_drag_changes_live_and_undo_restores_the_whole_gesture(self):
        canvas = self.canvas
        QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=QPoint(400, 280))
        QTest.mouseMove(canvas, QPoint(420, 270))
        QTest.mouseMove(canvas, QPoint(460, 260))
        self.assertEqual(self.changed.count(), 2)
        self.assertEqual(self.finished.count(), 0)
        QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=QPoint(790, 390))
        self.assertEqual(self.finished.count(), 1)
        self.assertTrue(canvas.can_undo)
        dialogue = canvas.areas.dialogue
        self.assertAlmostEqual(dialogue.left, 0.3)
        self.assertAlmostEqual(dialogue.top, 0.7)
        self.assertEqual(dialogue.width, self.initial.dialogue.width)
        self.assertTrue(canvas.areas.scene.contains(dialogue))
        canvas.undo()
        self.assertEqual(self.finished.count(), 2)
        self.assertEqual(canvas.areas, self.initial)
        self.assertFalse(canvas.can_undo)

    def test_move_scene_keeps_size_and_contains_dialogue(self):
        self.drag((400, 130), (200, 15))
        scene = self.canvas.areas.scene
        self.assertTrue(scene.contains(self.initial.dialogue))
        self.assertEqual(scene.width, self.initial.scene.width)
        self.assertEqual(scene.height, self.initial.scene.height)
        self.assertAlmostEqual(scene.left, 0)
        self.assertAlmostEqual(scene.top, 0)

    def test_redraw_uses_frame_coordinates_and_preserves_disabled_scene(self):
        canvas = self.canvas
        canvas.set_scene_enabled(False)
        canvas.resize(1000, 400)
        self.drag((40, 10), (200, 120))  # Letterbox.
        self.drag((500, 140), (502, 143))  # Accidental click.
        self.assertEqual(self.changed.count(), 1)
        self.drag((500, 140), (140, 20))
        self.assertEqual(canvas.areas.scene, self.initial.scene)
        dialogue = canvas.areas.dialogue
        self.assertAlmostEqual(dialogue.left, 0.05)
        self.assertAlmostEqual(dialogue.top, 0.05)
        self.assertAlmostEqual(dialogue.width, 0.45)
        self.assertAlmostEqual(dialogue.height, 0.3)
        canvas.set_scene_enabled(True)
        self.assertTrue(canvas.active_scene)
        self.assertTrue(canvas.areas.scene.contains(dialogue))
        self.assertTrue(canvas.areas.scene.contains(self.initial.scene))
        canvas.undo()
        self.assertFalse(canvas.active_scene)
        self.assertFalse(canvas.areas.enabled)
        self.assertEqual(canvas.areas.scene, self.initial.scene)

    def test_keyboard_moves_and_resizes_in_source_pixels(self):
        canvas = self.canvas
        QTest.keyClick(canvas, Qt.Key.Key_Space)
        self.assertFalse(canvas.active_scene)
        QTest.keyPress(canvas, Qt.Key.Key_Right, Qt.KeyboardModifier.AltModifier)
        self.assertAlmostEqual(canvas.areas.dialogue.left * 1600, 321)
        self.assertEqual(self.finished.count(), 0)
        QTest.keyRelease(canvas, Qt.Key.Key_Right, Qt.KeyboardModifier.AltModifier)
        QTest.keyClick(canvas, Qt.Key.Key_Up, Qt.KeyboardModifier.ShiftModifier)
        self.assertAlmostEqual(canvas.areas.dialogue.height * 800, 155)
        self.assertEqual(self.finished.count(), 2)
        canvas.undo()
        self.assertEqual(canvas.areas.dialogue.height, self.initial.dialogue.height)
        self.assertAlmostEqual(canvas.areas.dialogue.left * 1600, 321)

    def test_coordinates_preserve_fractional_bounds_and_undo_as_one_edit(self):
        dialogue = DialogRegion(0.12221, 0.65127, 0.72343, 0.24321)
        areas = ReadingAreas(dialogue, None, False)
        canvas = self.create_canvas(areas)
        canvas.resize(479, 510)
        QTest.keyClick(canvas, Qt.Key.Key_F2)
        editor = canvas.findChild(QDialog)
        editor.accept()
        self.assertEqual(canvas.areas, areas)
        self.assertFalse(canvas.can_undo)
        canvas.show_coordinates()
        editor = next(
            dialog for dialog in canvas.findChildren(QDialog) if dialog.isVisible()
        )
        left, top, width, _height = editor.findChildren(QSpinBox)
        self.assertEqual(top.value(), round(dialogue.top * 800))
        left.setValue(100)
        width.setValue(800)
        editor.accept()
        self.assertEqual(
            canvas.areas.dialogue,
            DialogRegion(100 / 1600, dialogue.top, 0.5, dialogue.height),
        )
        canvas.undo()
        self.assertEqual(canvas.areas, areas)

    def test_editing_one_pixel_axis_keeps_its_displayed_span(self):
        dialogue = DialogRegion(0.144, 0.144, 0.232, 0.232)
        areas = ReadingAreas(dialogue, None, False)
        frame = {"left": 0, "top": 0, "width": 100, "height": 100}
        pixels = dialogue.capture_box(frame)
        for axis, preserved in (
            ("left", ("top", "height")),
            ("top", ("left", "width")),
        ):
            with self.subTest(axis=axis):
                canvas = self.create_canvas(areas, (100, 100))
                canvas.show_coordinates()
                editor = canvas.findChild(QDialog)
                fields = dict(zip(frame, editor.findChildren(QSpinBox), strict=True))
                self.assertEqual(
                    {key: field.value() for key, field in fields.items()}, pixels
                )
                fields[axis].setValue(20)
                editor.accept()

                updated = canvas.areas.dialogue
                self.assertEqual(updated.capture_box(frame), pixels | {axis: 20})
                for key in preserved:
                    self.assertEqual(getattr(updated, key), getattr(dialogue, key))

    def test_editing_to_fractional_scene_boundary_preserves_other_axis(self):
        dialogue = DialogRegion(0.144, 0.65127, 0.232, 0.24321)
        scene = DialogRegion(0.105, 0.1, 0.8, 0.9)
        canvas = self.create_canvas(ReadingAreas(dialogue, scene, True), (100, 100))
        QTest.keyClick(canvas, Qt.Key.Key_Space)
        canvas.show_coordinates()
        editor = canvas.findChild(QDialog)
        left, _top, width, _height = editor.findChildren(QSpinBox)
        left.setValue(left.minimum())
        expected = left.value(), width.value()
        editor.accept()

        updated = canvas.areas.dialogue
        self.assertTrue(scene.contains(updated))
        pixels = updated.capture_box({"width": 100, "height": 100})
        self.assertEqual((pixels["left"], pixels["width"]), expected)
        self.assertEqual((updated.top, updated.height), (dialogue.top, dialogue.height))

    def test_coordinate_limits_follow_other_area_and_cancel_discards_input(self):
        self.canvas.show_coordinates()
        editor = self.canvas.findChild(QDialog)
        left, top, width, height = editor.findChildren(QSpinBox)
        left.setValue(0)
        top.setValue(0)
        self.assertEqual(width.minimum(), 1280)
        self.assertEqual(height.minimum(), 640)
        self.assertEqual(left.maximum(), 320)
        self.assertEqual(top.maximum(), 480)
        editor.reject()
        self.assertEqual(self.canvas.areas, self.initial)
        self.assertFalse(self.canvas.can_undo)

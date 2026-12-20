import os
import unittest
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from tests.pregeneration.job_fixtures import (  # noqa: E402
    ambiguous_fixture,
    clean_wav_bytes,
)
from tests.qt_task_fixtures import ManualThreadPool  # noqa: E402
from vntts.pregeneration.ui.audition import VoiceAuditionPanel  # noqa: E402
from vntts.speech.backends.fish.model import (  # noqa: E402
    MODEL_GGUF,
    MODEL_GGUF_IDENTITY,
    MODEL_GGUF_Q8,
    MODEL_GGUF_Q8_IDENTITY,
    MODEL_IDENTITY,
    MODEL_REPO,
)


class VoiceComparisonIdentityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.plan, self.group, _manifest = ambiguous_fixture(
            Path(temporary.name), reference_seconds=6.0
        )
        self.candidate = self.group.candidate_inventory[0]
        self.panel = VoiceAuditionPanel(
            Mock(),
            preview_service=Mock(),
            thread_pool=ManualThreadPool(),
        )
        self.addCleanup(self.panel.deleteLater)
        self.addCleanup(self.panel.shutdown)

    def assert_comparison(self, saved, candidate, *, backend, different):
        def plan_for(voice):
            group = replace(
                self.group,
                source_id=voice.source_id,
                candidates=(voice,),
                candidate_inventory=(voice,),
                narrator_candidate=None,
            )
            return replace(self.plan, synthesis_backend=backend, groups=(group,))

        self.panel.set_current_voice(plan_for(saved), "Saved voice")
        plan = plan_for(candidate)
        self.panel.start(plan, group_id=self.group.group_id)
        self.assertEqual(self.panel.current_voice_box.isHidden(), not different)
        self.assertEqual(
            self.panel.title(), "New voice" if different else "Current voice"
        )
        item = self.panel.reference_model.item(0, 0)
        self.assertEqual(item.icon().isNull(), different)
        self.assertEqual(item.font().bold(), not different)

    def test_recording_numbers_survive_sort_filter_and_return_to_current(self):
        alternate = replace(
            self.candidate,
            source_id="character:alternate",
            reference_sha256s=("d" * 64,),
            reference_duration_seconds=6.5,
            source_excerpts=("A different take.",),
        )
        entries = (replace(self.candidate, reference_duration_seconds=6.0), alternate)
        group = replace(
            self.group,
            source_id=self.candidate.source_id,
            candidates=entries,
            candidate_inventory=entries,
            narrator_candidate=None,
        )
        plan = replace(self.plan, groups=(group,))
        panel = self.panel
        saved = replace(self.candidate, reference_duration_seconds=None)
        saved_group = replace(group, candidates=(saved,), candidate_inventory=(saved,))
        panel.set_current_voice(replace(plan, groups=(saved_group,)), "Saved voice")
        panel.start(plan, group_id=group.group_id)
        panel.reference_proxy.sort(1, Qt.SortOrder.DescendingOrder)
        panel.reference_table.setCurrentIndex(panel.reference_proxy.index(0, 1))
        self.assertEqual(panel.candidate_recording.text(), "Ref 2 (6.5 s)")
        self.assertEqual(panel.current_recording.text(), "Ref 1 (6.0 s)")
        self.assertFalse(panel.current_voice_box.isHidden())
        panel.preview_text.setPlainText("Keep my phrase.")
        panel.reference_search.setText("unlisted")
        self.assertFalse(panel.select_current.isHidden())
        panel.select_current.click()
        self.assertEqual(panel.reference_search.text(), "unlisted")
        self.assertFalse(panel.reference_table.currentIndex().isValid())
        self.assertTrue(panel.pinned_recording.property("selected"))
        panel.reference_search.clear()
        self.assertEqual(panel.reference_proxy.rowCount(), 1)
        self.assertEqual(panel.reference_proxy.index(0, 1).data(), "2")
        self.assertTrue(panel.candidate_recording.text().startswith("Ref 1"))
        self.assertTrue(panel.current_voice_box.isHidden())
        self.assertEqual(panel.preview_text.toPlainText(), "Keep my phrase.")

    def test_same_wav_ignores_saved_alias_and_donor_metadata(self):
        saved = replace(
            self.candidate,
            source_id="character:voicelibrary1234",
            source_character="Narrator",
            source_speaker="Voicelibrary1234",
            source_excerpts=("Saved excerpt.",),
        )
        for backend in (
            "moss-tts",
            "pocket-tts",
            "chatterbox-nano",
            "qwen-tts",
            "fish-s2-pro",
        ):
            with self.subTest(backend=backend):
                self.assert_comparison(
                    saved, self.candidate, backend=backend, different=False
                )

    def test_recording_draft_restores_identity_after_sorting_and_inventory_changes(
        self,
    ):
        alternate = replace(
            self.candidate,
            source_id="character:alternate",
            reference_sha256s=("d" * 64,),
            reference_duration_seconds=6.5,
        )
        group = replace(
            self.group,
            source_id=self.candidate.source_id,
            candidates=(self.candidate, alternate),
            candidate_inventory=(self.candidate, alternate),
            narrator_candidate=None,
        )
        panel = self.panel
        panel.start(replace(self.plan, groups=(group,)), group_id=group.group_id)
        panel.reference_proxy.sort(1, Qt.SortOrder.DescendingOrder)
        panel.reference_table.setCurrentIndex(panel.reference_proxy.index(0, 1))
        draft = panel.selected_recording
        self.assertEqual(
            draft, (alternate.source_id, alternate.reference_sha256s, False)
        )
        panel.preview_text.setPlainText("My comparison phrase.")
        changed = replace(group, source_id=alternate.source_id)
        panel.start(
            replace(self.plan, groups=(changed,)),
            group_id=group.group_id,
            selected_recording=draft,
        )
        self.assertEqual(panel.selected_recording, draft)
        self.assertEqual(panel.candidate_recording.text(), "Ref 1 (6.5 s)")
        self.assertEqual(panel.preview_text.toPlainText(), "My comparison phrase.")
        self.assertEqual(
            panel.reference_table.currentIndex().row(),
            panel.reference_proxy.mapFromSource(
                panel.reference_model.index(0, 1)
            ).row(),
        )

        for unavailable in (
            (),
            (replace(alternate, reference_sha256s=("e" * 64,)),),
            (replace(alternate, reference_duration_seconds=0.1),),
        ):
            with self.subTest(unavailable=unavailable):
                inventory = (self.candidate, *unavailable)
                changed = replace(
                    group, candidates=inventory, candidate_inventory=inventory
                )
                panel.start(
                    replace(self.plan, groups=(changed,)),
                    group_id=group.group_id,
                    selected_recording=draft,
                )
                self.assertEqual(panel.current_selection[2], self.candidate.source_id)
                self.assertIn("no longer available", panel.status.toPlainText())

    def test_non_qwen_transcripts_do_not_change_same_recording(self):
        saved = replace(self.candidate, reference_transcript="Saved words.")
        selected = replace(self.candidate, reference_transcript="Other metadata.")
        for backend in ("moss-tts", "pocket-tts", "chatterbox-nano", "coqui-xtts"):
            with self.subTest(backend=backend):
                self.assert_comparison(
                    saved, selected, backend=backend, different=False
                )

    def test_fish_preview_configuration_uses_effective_model_and_profile(self):
        group = replace(
            self.group,
            source_id=self.candidate.source_id,
            candidates=(self.candidate,),
            candidate_inventory=(self.candidate,),
            narrator_candidate=None,
        )
        plan = replace(
            self.plan,
            groups=(group,),
            synthesis_backend="fish-s2-pro",
            synthesis_model=MODEL_IDENTITY,
            synthesis_profile="stable",
        )
        self.panel.set_current_voice(plan, "Current story voice")
        for windows, model, different in (
            (False, None, False),
            (False, MODEL_REPO, False),
            (False, MODEL_IDENTITY, False),
            (False, "local-fish-model", True),
            (True, None, False),
            (True, "local-fish-model", False),
            (True, MODEL_GGUF, False),
            (True, MODEL_GGUF_IDENTITY, False),
            (True, MODEL_GGUF_Q8, True),
            (True, MODEL_GGUF_Q8_IDENTITY, True),
        ):
            with (
                self.subTest(windows=windows, model=model),
                patch(
                    "vntts.speech.backends.fish.model.is_windows_x64",
                    return_value=windows,
                ),
            ):
                self.panel.start(
                    replace(plan, synthesis_model=model, synthesis_profile="default"),
                    group_id=group.group_id,
                )
                self.assertEqual(self.panel.current_voice_box.isHidden(), not different)
                self.assertEqual(
                    self.panel.title(), "New voice" if different else "Current voice"
                )

    def test_different_recording_or_reference_order_keeps_comparison(self):
        original = self.candidate.reference_sha256s[0]
        other = sha256(clean_wav_bytes(amplitude=0.2)).hexdigest()
        self.assertNotEqual(original, other)
        for saved_refs, selected_refs in (
            ((original,), (other,)),
            ((original, other), (other, original)),
            ((original,), (original, other)),
        ):
            with self.subTest(saved=saved_refs, selected=selected_refs):
                self.assert_comparison(
                    replace(self.candidate, reference_sha256s=saved_refs),
                    replace(self.candidate, reference_sha256s=selected_refs),
                    backend="moss-tts",
                    different=True,
                )

    def test_presets_use_speaker_identity(self):
        saved = replace(
            self.candidate,
            source_id="preset:alba",
            source_character="Alba",
            source_speaker="alba",
            reference_sha256s=(),
        )
        for speaker, different in (("alba", False), ("marius", True)):
            with self.subTest(speaker=speaker):
                selected = replace(
                    saved,
                    source_id=f"preset-alias:{speaker}",
                    source_character="Preset alias",
                    source_speaker=speaker,
                )
                self.assert_comparison(
                    saved, selected, backend="pocket-tts", different=different
                )

    def test_coqui_keeps_speaker_as_synthesis_input_with_same_wav(self):
        selected = replace(self.candidate, source_speaker="other-speaker")
        self.assert_comparison(
            self.candidate, selected, backend="coqui-xtts", different=True
        )

    def test_transcript_conditioning_preserves_meaningful_changes(self):
        saved = replace(self.candidate, reference_transcript="Original words.")
        for backend in ("qwen-tts", "fish-s2-pro"):
            for transcript in ("Different words.", None, ""):
                with self.subTest(backend=backend, transcript=transcript):
                    self.assert_comparison(
                        saved,
                        replace(self.candidate, reference_transcript=transcript),
                        backend=backend,
                        different=True,
                    )

    def test_qwen_normalizes_empty_and_surrounding_transcript_whitespace(self):
        for saved_text, selected_text in (
            (None, ""),
            (None, " \t "),
            ("", None),
            ("Original words.", " Original words. "),
        ):
            with self.subTest(saved=saved_text, selected=selected_text):
                self.assert_comparison(
                    replace(self.candidate, reference_transcript=saved_text),
                    replace(self.candidate, reference_transcript=selected_text),
                    backend="qwen-tts",
                    different=False,
                )


if __name__ == "__main__":
    unittest.main()

import io
import json
import os
import unittest
import wave
import zipfile
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from scripts import moss_native_pause_probe as probe
from tests.pregeneration.job_fixtures import clean_wav_bytes
from tests.regular_file_fixtures import RegularFileGate, swap_at_acquisition
from tests.speech.backends.moss.native_fixtures import FakeNativeBackend as _FakeBackend
from tests.speech.backends.moss.native_fixtures import OwnedServer as _OwnedServer
from vntts.authoring.speech_quality import SpeechSilenceSpan
from vntts.settings import AppSettings
from vntts.speech.synthesis import SynthesisCompletion
from vntts.voice_library import VoiceLibrary
from vntts.voices import CharacterVoice, CharacterVoiceRegistry, VoiceManifestError


class _LimitedThenInterruptedBackend(_FakeBackend):
    def render(self, request):
        self.requests.append(request)
        self._http("POST", "/tts", {"text": request.text})
        if len(self.requests) == 2:
            raise KeyboardInterrupt
        return self._result(request, SynthesisCompletion.LIMITED)


class _NoRawBackend(_FakeBackend):
    def render(self, request):
        self.requests.append(request)
        return self._result(request, SynthesisCompletion.COMPLETE)


class _LimitedThenReplacementBackend(_FakeBackend):
    def __init__(self, registry, *, replacement_stops, **options):
        super().__init__(registry, **options)
        self.replacement_stops = replacement_stops
        self.server = _OwnedServer(101)

    def render(self, request):
        self.requests.append(request)
        self._http("POST", "/tts", {"text": request.text})
        if len(self.requests) == 1:
            self.server.returncode = 0
            return self._result(request, SynthesisCompletion.LIMITED)
        if len(self.requests) == 2:
            self.server = _OwnedServer(202)
        return self._result(request, SynthesisCompletion.COMPLETE)

    def shutdown(self):
        super().shutdown()
        if self.replacement_stops:
            self.server.returncode = 0


def _options(root):
    reference = root / "reference.wav"
    reference.write_bytes(clean_wav_bytes())
    return SimpleNamespace(
        reference=reference, output=root / "probe", model=None, executable=None
    )


class MossNativePauseProbeTest(unittest.TestCase):
    def test_raw_channel_metrics_skip_unused_silence_spans(self):
        output = io.BytesIO()
        with wave.open(output, "wb") as writer:
            writer.setnchannels(2)
            writer.setsampwidth(2)
            writer.setframerate(48000)
            writer.writeframes(b"\0\0\xe8\x03" * 48000)
        with patch(
            "vntts.authoring.speech_quality.SpeechSilenceSpan",
            wraps=SpeechSilenceSpan,
        ) as create_span:
            report = probe._raw_measurements(output.getvalue())
        self.assertEqual(report["sample_rate"], 48000)
        self.assertEqual(report["wav_frames"], 48000)
        self.assertEqual(report["seconds"], 1.0)
        for channel in ("left", "right", "mono"):
            silent = channel == "left"
            self.assertEqual(
                report[channel],
                {
                    "silence_ratio": 1.0 if silent else 0.0,
                    "leading_silence_seconds": 1.0 if silent else 0.0,
                    "trailing_silence_seconds": 1.0 if silent else 0.0,
                    "longest_internal_silence_seconds": 0.0,
                    "analysis_version": 2,
                },
            )
        create_span.assert_not_called()

    def test_failed_archive_preserves_existing_destination_and_primary_error(self):
        for stage in ("close", "write", "replace"):
            for fail_cleanup in (False, True):
                with (
                    self.subTest(stage=stage, fail_cleanup=fail_cleanup),
                    TemporaryDirectory() as temporary,
                ):
                    root = Path(temporary)
                    output = root / "probe"
                    output.mkdir()
                    (output / "report.json").write_text("{}")
                    archive = root / "probe.zip"
                    archive.write_bytes(b"existing archive")
                    primary = KeyboardInterrupt(stage)
                    cleanup_error = OSError("unlink failed")
                    cleanup_error.add_note("unlink detail")
                    failure_target = {
                        "close": "os.close",
                        "write": "scripts.moss_native_pause_probe.shutil.copyfileobj",
                        "replace": "pathlib.Path.replace",
                    }[stage]
                    original_close = probe.os.close
                    original_unlink = Path.unlink
                    staging_path = None

                    def fail(*args, **kwargs):
                        nonlocal staging_path
                        staging_path = next(root.glob(".probe.zip-*"))
                        if stage == "close":
                            original_close(args[0])
                        raise primary

                    def unlink(path, *, missing_ok=False):
                        if fail_cleanup:
                            raise cleanup_error
                        original_unlink(path, missing_ok=missing_ok)

                    with (
                        patch(failure_target, side_effect=fail),
                        patch.object(
                            Path, "unlink", autospec=True, side_effect=unlink
                        ) as cleanup,
                        self.assertRaises(KeyboardInterrupt) as caught,
                    ):
                        probe._write_archive(output, archive)

                    self.assertIs(caught.exception, primary)
                    cleanup.assert_called_once_with(staging_path, missing_ok=True)
                    self.assertEqual(archive.read_bytes(), b"existing archive")
                    self.assertEqual(
                        getattr(primary, "__notes__", []),
                        [
                            "Probe archive temporary file cleanup failed: unlink failed",
                            "unlink detail",
                        ]
                        if fail_cleanup
                        else [],
                    )
                    self.assertEqual(
                        len(list(root.glob(".probe.zip-*"))), int(fail_cleanup)
                    )

    @unittest.skipUnless(
        hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"), "POSIX FIFO"
    )
    def test_archive_source_refuses_fifo_before_member_metadata_and_recovers(self):
        for recursive in (False, True):
            with self.subTest(recursive=recursive), TemporaryDirectory() as temporary:
                root = Path(temporary)
                output = root / "probe"
                source = (
                    output / "nested" / "report.json"
                    if recursive
                    else output / "report.json"
                )
                source.parent.mkdir(parents=True)
                source.write_bytes(b'{"report": "unchanged"}')
                archive = root / "probe.zip"
                archive.write_bytes(b"existing archive")
                gate: RegularFileGate = {"path": source, "armed": True}
                with (
                    swap_at_acquisition(self, gate),
                    patch.object(zipfile.ZipInfo, "from_file") as metadata,
                    self.assertRaisesRegex(OSError, "regular file"),
                ):
                    probe._write_archive(output, archive, recursive=recursive)
                metadata.assert_not_called()
                self.assertEqual(archive.read_bytes(), b"existing archive")
                self.assertEqual(list(root.glob(".probe.zip-*")), [])
                probe._write_archive(output, archive, recursive=recursive)
                with zipfile.ZipFile(archive) as bundle:
                    self.assertEqual(
                        bundle.read(source.relative_to(output).as_posix()),
                        b'{"report": "unchanged"}',
                    )

    def test_archive_matches_stdlib_bytes_metadata_and_closes_sources(self):
        for recursive, failure in (
            (False, False),
            (False, True),
            (True, False),
            (True, True),
        ):
            with (
                self.subTest(recursive=recursive, failure=failure),
                TemporaryDirectory() as temporary,
            ):
                root = Path(temporary)
                output = root / "probe"
                output.mkdir()
                payloads = {
                    "z-report.json": b'{"report": 1}',
                    "a-raw.wav": clean_wav_bytes(),
                    "b-output-mono.wav": clean_wav_bytes(amplitude=0.11),
                }
                if recursive:
                    payloads["nested/report.json"] = b'{"nested": true}'
                for name, payload in payloads.items():
                    path = output / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(payload)
                    path.chmod(0o640)
                    os.utime(path, (1700000000, 1700000000))
                (output / "ignored.txt").write_bytes(b"excluded")
                expected = root / "stdlib.zip"
                with zipfile.ZipFile(
                    expected, "w", compression=zipfile.ZIP_STORED
                ) as bundle:
                    for name in sorted(payloads):
                        bundle.write(output / name, name)
                archive = root / "probe.zip"
                archive.write_bytes(b"existing archive")
                sources = []
                acquire = probe.open_regular_binary
                capture_metadata = zipfile.ZipInfo.from_file
                copy = probe.shutil.copyfileobj
                error = OSError("copy failed")

                @contextmanager
                def admitted(path):
                    with acquire(path) as source:
                        sources.append(source)
                        yield source

                def metadata(*args, **kwargs):
                    self.assertFalse(sources[-1].closed)
                    return capture_metadata(*args, **kwargs)

                def copied(source, member):
                    self.assertIs(source, sources[-1])
                    self.assertFalse(source.closed)
                    if failure:
                        member.write(source.read(7))
                        raise error
                    copy(source, member)

                with (
                    patch.object(probe, "open_regular_binary", admitted),
                    patch.object(zipfile.ZipInfo, "from_file", side_effect=metadata),
                    patch.object(probe.shutil, "copyfileobj", side_effect=copied),
                ):
                    if failure:
                        with self.assertRaises(OSError) as caught:
                            probe._write_archive(output, archive, recursive=recursive)
                        self.assertIs(caught.exception, error)
                        self.assertEqual(archive.read_bytes(), b"existing archive")
                    else:
                        probe._write_archive(output, archive, recursive=recursive)
                        self.assertEqual(archive.read_bytes(), expected.read_bytes())
                self.assertEqual(len(sources), 1 if failure else len(payloads))
                self.assertTrue(all(source.closed for source in sources))
                self.assertEqual(list(root.glob(".probe.zip-*")), [])

    def test_unrelated_log_events_do_not_disrupt_native_evidence(self):
        class LoggedBackend(_FakeBackend):
            def render(self, request):
                probe.support.record_native_speech(
                    operation="fresh-generation", outcome="complete"
                )
                return super().render(request)

        log = probe.support.NativeSpeechLog()
        log.add("info", "An unrelated log event has no native details")
        with TemporaryDirectory() as temporary:
            options = _options(Path(temporary))
            with patch.object(probe.support, "native_speech_log", log):
                self.assertEqual(
                    probe.run(
                        options,
                        backend_factory=LoggedBackend,
                        path_check=lambda _model: (
                            Path("server"),
                            Path("model.gguf"),
                            Path("codec.gguf"),
                        ),
                        settings_loader=AppSettings,
                    ),
                    0,
                )
            report = json.loads((options.output / "report.json").read_text())
            self.assertTrue(report["all_requests_complete"])
            self.assertEqual(len(report["attempts"]), 6)
            self.assertTrue(
                all(
                    attempt["native"]["outcome"] == "complete"
                    for attempt in report["attempts"]
                )
            )
            original = LoggedBackend.instances[-1]
            self.assertEqual(original._http.__func__, _FakeBackend._http)

    def test_missing_raw_responses_never_count_as_complete_evidence(self):
        with TemporaryDirectory() as temporary:
            options = _options(Path(temporary))

            self.assertEqual(
                probe.run(
                    options,
                    backend_factory=_NoRawBackend,
                    path_check=lambda _model: (
                        Path("server"),
                        Path("model.gguf"),
                        Path("codec.gguf"),
                    ),
                    settings_loader=lambda: SimpleNamespace(tts_model=None),
                ),
                0,
            )

            report = json.loads((options.output / "report.json").read_text())
            self.assertFalse(report["all_requests_complete"])
            self.assertFalse(report["all_requests_terminal"])

    def test_required_alternate_uses_another_usable_saved_game_voice(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            narrator = root / "narrator.wav"
            alternate = root / "alternate.wav"
            narrator.write_bytes(clean_wav_bytes())
            alternate.write_bytes(clean_wav_bytes(amplitude=0.11))
            registry = CharacterVoiceRegistry(
                (
                    CharacterVoice("Narrator", "narrator", narrator),
                    CharacterVoice("Centurion", "centurion", alternate),
                )
            )

            qualification, selected_registry = probe._qualification_alternate(
                SimpleNamespace(
                    alternate_reference=None,
                    require_changing_voice=True,
                ),
                registry,
                narrator,
            )

            self.assertEqual(qualification, ("Centurion", alternate.resolve()))
            self.assertIs(selected_registry, registry)

    def test_replacement_servers_all_receive_shutdown_receipts(self):
        for replacement_stops, expected in ((False, False), (True, True)):
            with self.subTest(replacement_stops=replacement_stops):
                with TemporaryDirectory() as temporary:
                    options = _options(Path(temporary))
                    self.assertEqual(
                        probe.run(
                            options,
                            backend_factory=lambda registry, **options: (
                                _LimitedThenReplacementBackend(
                                    registry,
                                    replacement_stops=replacement_stops,
                                    **options,
                                )
                            ),
                            path_check=lambda _: (
                                Path("server"),
                                Path("model.gguf"),
                                Path("codec.gguf"),
                            ),
                            settings_loader=lambda: SimpleNamespace(tts_model=None),
                        ),
                        0 if replacement_stops else 1,
                    )
                    report = json.loads((options.output / "report.json").read_text())
                    self.assertFalse(report["all_requests_complete"])
                    self.assertTrue(report["all_requests_terminal"])
                    self.assertEqual(report["exit_code"], 0 if replacement_stops else 1)
                    receipt = report["server_shutdown"]
                    self.assertEqual(receipt["confirmed_exited"], expected)
                    self.assertEqual(
                        [item["pid"] for item in receipt["servers"]], [101, 202]
                    )

    def test_surviving_owned_server_fails_probe_and_retains_report(self):
        def factory(registry, **options):
            backend = _FakeBackend(registry, **options)
            backend.server = SimpleNamespace(pid=123, poll=lambda: None)
            return backend

        with TemporaryDirectory() as temporary:
            options = _options(Path(temporary))
            self.assertEqual(
                probe.run(
                    options,
                    backend_factory=factory,
                    path_check=lambda _: (
                        Path("server"),
                        Path("model.gguf"),
                        Path("codec.gguf"),
                    ),
                    settings_loader=lambda: SimpleNamespace(tts_model=None),
                ),
                1,
            )
            report = json.loads((options.output / "report.json").read_text())
            self.assertFalse(report["server_shutdown"]["confirmed_exited"])
            self.assertIn("still running", report["shutdown_error"])
            self.assertTrue(options.output.with_suffix(".zip").is_file())

    def test_missing_explicit_narrator_never_falls_back_to_base_voice(self):
        with TemporaryDirectory() as temporary:
            reference = Path(temporary) / "old.wav"
            reference.write_bytes(clean_wav_bytes(seconds=0.06075, sample_rate=24000))
            settings = AppSettings()
            library = VoiceLibrary(Path(temporary) / "library")
            library.select("Narrator", route="voice", source_id="character:missing")

            def missing_voice(_settings, *, voice_library):
                raise VoiceManifestError("selected voice is no longer available")

            with self.assertRaisesRegex(
                VoiceManifestError, "selected voice is no longer available"
            ):
                probe._saved_narrator_reference(
                    settings,
                    missing_voice,
                    library,
                )

    def test_probe_writes_cacheless_stereo_comparison_and_stops_backend(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            options = _options(root)
            _FakeBackend.instances.clear()

            self.assertEqual(
                probe.run(
                    options,
                    backend_factory=_FakeBackend,
                    path_check=lambda _model: (
                        Path("server"),
                        Path("model.gguf"),
                        Path("codec.gguf"),
                    ),
                    settings_loader=lambda: SimpleNamespace(tts_model=None),
                ),
                0,
            )

            report = json.loads((options.output / "report.json").read_text())
            self.assertEqual(report["http_capture_method"], "_http")
            self.assertTrue(report["all_requests_complete"])
            self.assertEqual(report["exit_code"], 0)
            self.assertEqual(report["reference"], "reference.wav")
            self.assertEqual(report["reference_preflight"]["path"], "reference.wav")
            self.assertTrue(report["contains_generated_voice_audio"])
            self.assertNotIn(str(root.resolve()), json.dumps(report))
            self.assertIsNone(report["server_shutdown"]["confirmed_exited"])
            self.assertEqual(len(report["attempts"]), 6)
            joined = next(
                item
                for item in report["attempts"]
                if item["id"].endswith("stable-joined")
            )
            sentences = next(
                item
                for item in report["attempts"]
                if item["id"].endswith("stable-sentences")
            )
            self.assertEqual(
                joined["production_limits"], sentences["production_limits"]
            )
            self.assertEqual(joined["raw_quality"]["mono"]["analysis_version"], 2)
            for attempt in report["attempts"]:
                self.assertGreaterEqual(attempt["output_wav_validation_s"], 0)
                self.assertGreaterEqual(attempt["raw_wav_validation_s"], 0)
                self.assertTrue(
                    (options.output / attempt["files"]["raw_wav"]["path"]).is_file()
                )
                self.assertTrue(
                    (
                        options.output / attempt["files"]["output_mono_wav"]["path"]
                    ).is_file()
                )
                self.assertTrue((options.output / f"{attempt['id']}.json").is_file())
            backend = _FakeBackend.instances[0]
            self.assertTrue(backend.shutdown_called)
            self.assertFalse(Path(backend.options["prompt_cache_directory"]).exists())
            self.assertFalse((options.output / ".cache-disabled").exists())
            self.assertTrue(all(request.seed == 1 for request in backend.requests))
            self.assertTrue(
                all(
                    request.cache_policy is probe.SynthesisCachePolicy.BYPASS
                    for request in backend.requests
                )
            )
            archive = options.output.with_suffix(".zip")
            self.assertTrue(archive.is_file())
            with zipfile.ZipFile(archive) as bundle:
                self.assertIn("report.json", bundle.namelist())
                self.assertIn(joined["files"]["raw_wav"]["path"], bundle.namelist())
                self.assertIn(
                    joined["files"]["output_mono_wav"]["path"], bundle.namelist()
                )

    def test_probe_records_cold_warm_and_changed_voice_phases(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            options = _options(root)
            options.alternate_reference = root / "alternate.wav"
            options.alternate_reference.write_bytes(clean_wav_bytes(amplitude=0.11))
            options.require_changing_voice = True
            options.timing_sequence = True

            self.assertEqual(
                probe.run(
                    options,
                    backend_factory=_FakeBackend,
                    path_check=lambda _model: (
                        Path("server"),
                        Path("model.gguf"),
                        Path("codec.gguf"),
                    ),
                    settings_loader=lambda: SimpleNamespace(tts_model=None),
                ),
                0,
            )

            report = json.loads((options.output / "report.json").read_text())
            self.assertEqual(report["expected_attempt_count"], 9)
            self.assertTrue(report["all_requests_complete"])
            self.assertTrue(report["all_requests_terminal"])
            self.assertEqual(
                [
                    attempt["phase"]
                    for attempt in report["attempts"]
                    if attempt["phase"]
                    in {
                        "same-voice-warm",
                        "changed-voice-cold",
                        "changed-voice-warm",
                    }
                ],
                ["same-voice-warm", "changed-voice-cold", "changed-voice-warm"],
            )
            self.assertEqual(report["alternate_reference"]["name"], "alternate.wav")

    def test_probe_never_overwrites_an_existing_output_directory(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            options = _options(root)
            options.output.mkdir()
            marker = options.output / "keep.txt"
            marker.write_text("keep", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "already exists"):
                probe.run(
                    options,
                    backend_factory=_FakeBackend,
                    settings_loader=lambda: SimpleNamespace(tts_model=None),
                )
            self.assertEqual(marker.read_text(encoding="utf-8"), "keep")

    def test_omitted_reference_uses_only_the_saved_narrator_reference(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            reference = root / "saved.wav"
            reference.write_bytes(clean_wav_bytes())
            options = SimpleNamespace(
                reference=None,
                output=root / "probe",
                model=Path("model.gguf"),
                executable=None,
            )
            registry = CharacterVoiceRegistry(
                (CharacterVoice("Narrator", "narrator", reference),)
            )
            _FakeBackend.instances.clear()

            self.assertEqual(
                probe.run(
                    options,
                    backend_factory=_FakeBackend,
                    path_check=lambda _model: (
                        Path("server"),
                        Path("model.gguf"),
                        Path("codec.gguf"),
                    ),
                    settings_loader=lambda: AppSettings(tts_model="saved-model"),
                    registry_initializer=lambda _settings, **_kwargs: registry,
                    voice_library=VoiceLibrary(root / "library"),
                ),
                0,
            )
            self.assertIs(_FakeBackend.instances[0].registry, registry)

    def test_omitted_reference_rejects_an_ambiguous_saved_narrator(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            first, second = root / "one.wav", root / "two.wav"
            first.write_bytes(b"one")
            second.write_bytes(b"two")
            options = SimpleNamespace(
                reference=None,
                output=root / "probe",
                model=Path("model.gguf"),
                executable=None,
            )
            registry = SimpleNamespace(
                resolve=lambda _name: SimpleNamespace(references=(first, second))
            )

            with self.assertRaisesRegex(ValueError, "pass --reference PATH"):
                probe.run(
                    options,
                    settings_loader=lambda: AppSettings(tts_model="saved-model"),
                    registry_initializer=lambda _settings, **_kwargs: registry,
                )

    def test_limited_and_interrupted_attempts_keep_reports_raw_audio_and_archive(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            options = _options(root)
            _LimitedThenInterruptedBackend.instances.clear()

            self.assertEqual(
                probe.run(
                    options,
                    backend_factory=_LimitedThenInterruptedBackend,
                    path_check=lambda _model: (
                        Path("server"),
                        Path("model.gguf"),
                        Path("codec.gguf"),
                    ),
                    settings_loader=lambda: SimpleNamespace(tts_model=None),
                ),
                130,
            )
            report = json.loads((options.output / "report.json").read_text())
            self.assertTrue(report["interrupted"])
            self.assertEqual(
                [item["completion"] for item in report["attempts"]],
                ["limited", "cancelled"],
            )
            self.assertEqual(
                report["attempts"][0]["result"]["limits"],
                report["attempts"][0]["production_limits"],
            )
            self.assertTrue(report["attempts"][1]["interrupted"])
            self.assertTrue(
                (
                    options.output / report["attempts"][1]["files"]["raw_wav"]["path"]
                ).is_file()
            )
            self.assertEqual(
                len(_LimitedThenInterruptedBackend.instances[0].requests), 2
            )
            self.assertTrue(_LimitedThenInterruptedBackend.instances[0].shutdown_called)
            self.assertTrue(options.output.with_suffix(".zip").is_file())

    def test_missing_native_assets_never_construct_the_backend(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            options = _options(root)
            _FakeBackend.instances.clear()

            self.assertEqual(
                probe.run(
                    options,
                    backend_factory=_FakeBackend,
                    path_check=lambda _model: (_ for _ in ()).throw(
                        RuntimeError("assets missing")
                    ),
                    settings_loader=lambda: SimpleNamespace(tts_model=None),
                ),
                1,
            )
            report = json.loads((options.output / "report.json").read_text())
            self.assertIn("assets missing", report["error"])
            self.assertFalse(_FakeBackend.instances)
            self.assertTrue(options.output.with_suffix(".zip").is_file())

    def test_unusable_reference_is_reported_without_loading_native_runtime(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            options = _options(root)
            options.reference.write_bytes(
                clean_wav_bytes(seconds=0.06075, sample_rate=24000)
            )
            _FakeBackend.instances.clear()

            def no_native_probe(_model):
                self.fail("invalid reference must fail before native runtime checks")

            self.assertEqual(
                probe.run(
                    options,
                    backend_factory=_FakeBackend,
                    path_check=no_native_probe,
                    settings_loader=lambda: SimpleNamespace(tts_model=None),
                ),
                1,
            )
            self.assertFalse(_FakeBackend.instances)
            with zipfile.ZipFile(options.output.with_suffix(".zip")) as archive:
                report = json.loads(archive.read("report.json"))
            self.assertEqual(report["attempts"], [])
            self.assertEqual(report["reference_preflight"]["duration_seconds"], 0.061)
            self.assertIn("duration-under-1-second", report["error"])
            self.assertIn("--reference PATH", report["error"])


if __name__ == "__main__":
    unittest.main()

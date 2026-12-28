from PyInstaller.utils.hooks import collect_all, collect_data_files, copy_metadata


def collect_packaged_dependencies(datas, binaries, hidden_imports):
    datas.extend(
        collect_data_files(
            "vntts",
            includes=[
                "icons/lucide/*.svg",
                "icons/lucide/LICENSE",
                "speech/backends/zonos/assets/*",
            ],
        )
    )
    # Transformers imports kernels, which reads its dependency table at import.
    datas.extend(collect_data_files("kernels"))
    provider_datas, provider_binaries, provider_imports = collect_all("r1999extractor")
    datas.extend(provider_datas)
    binaries.extend(provider_binaries)
    hidden_imports.extend(provider_imports)

    for package in (
        "TTS",
        "coqpit",
        "gruut",
        "ko_speech_tools",
        "trainer",
        "rapidocr",
        "rapidfuzz",
        "onnxruntime",
        "onnx_asr",
        "speechbrain",
        "hyperpyyaml",
        "parselmouth",
    ):
        package_datas, package_binaries, package_imports = collect_all(package)
        datas.extend(package_datas)
        binaries.extend(package_binaries)
        hidden_imports.extend(package_imports)

    for distribution in (
        "coqui-tts",
        "coqpit",
        "gruut",
        "ko-speech-tools",
        "torch",
        "torchaudio",
        "torchcodec",
        "trainer",
        "transformers",
        "reverse1999-extractor",
        "onnx-asr",
        "speechbrain",
        "praat-parselmouth",
    ):
        try:
            datas.extend(copy_metadata(distribution))
        except Exception:
            if distribution in {"onnx-asr", "speechbrain", "praat-parselmouth"}:
                raise
            pass

"""Render all Mandarin voice lines on the local CPU using the Chinese MeloTTS release."""
import argparse
import hashlib
import os
from pathlib import Path
import sys
import wave
import numpy as np
from demo_narration import STUDIO, cues


def generate(only):
    STUDIO.mkdir(parents=True, exist_ok=True)
    os.chdir(STUDIO.parent)
    sys.path.insert(0, str(STUDIO.parent / "vendor"))
    import sherpa_onnx as onnx
    root = Path("neural/vits-melo-tts-zh_en")
    with (root.parent / "melo.tar.bz2").open("rb") as fp:
        assert hashlib.file_digest(fp, "sha256").hexdigest() == (
            "e58351ed7149f290a54534538badd4077cdbe6fddc964b24d0bee870415d1514")
    dest = STUDIO / "voice_Melo"
    dest.mkdir(exist_ok=True)
    vits = onnx.OfflineTtsVitsModelConfig(
        model=str(root / "model.onnx"), tokens=str(root / "tokens.txt"),
        lexicon=str(root / "lexicon.txt"), noise_scale=.51, noise_scale_w=.58,
    )
    conf = onnx.OfflineTtsConfig(
        model=onnx.OfflineTtsModelConfig(vits=vits, num_threads=4, provider="cpu"),
        rule_fsts=str(root / "new_heteronym.fst"), max_num_sentences=1)
    if not conf.validate():
        raise ValueError("Missing offline speech assets")
    engine = onnx.OfflineTts(conf)
    for row in cues():
        if only and row["id"] not in only:
            continue
        sound = engine.generate(row["text"], sid=0, speed=.90)
        y = np.asarray(sound.samples, dtype=float)
        assert np.all(np.isfinite(y)) and .9 < len(y) / sound.sample_rate < 14
        out = (y * (28800 / np.max(np.abs(y)))).astype("<i2")
        with wave.open(str(dest / (row["id"] + ".wav")), "wb") as fp:
            fp.setparams((1, 2, sound.sample_rate, 0, "NONE", "not compressed"))
            fp.writeframes(out.tobytes())
        print(row["id"], round(len(y) / sound.sample_rate, 3), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("only", nargs="*")
    generate(ap.parse_args().only)

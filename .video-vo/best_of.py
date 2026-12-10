"""Lahgtna 2.0 through Rawi's own engine: per sentence, up to N takes, keep the take Whisper reads back best."""
import json, re, sys, unicodedata
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from faster_whisper import WhisperModel
from rawi.cli import _ensure_pulled
from rawi.config import get_settings
from rawi.engines.factory import create_engine

N, TEMP = 3, 0.6
spec, local = _ensure_pulled("lahgtna", True)
eng = create_engine(spec, local.path, get_settings().device)
eng.load()
asr = WhisperModel("large-v3-turbo", device="cpu", compute_type="int8")

def norm(s):
    s = re.sub(r"[ً-ْـ]", "", s)
    s = re.sub(r"[أإآ]", "ا", s).replace("ة", "ه").replace("ى", "ي")
    return re.sub(r"[^\w]", "", s.lower())

def cer(a, b):
    a, b = norm(a), norm(b)
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (ca != cb))
    return d[len(b)] / max(1, len(b))

out = Path(".video-vo/out"); out.mkdir(parents=True, exist_ok=True)
report = {}
for line in open(".video-vo/lines_ar.tsv", encoding="utf-8"):
    if not line.strip():
        continue
    sid, text = line.rstrip("\n").split("\t")
    pieces = []
    for k, sent in enumerate(eng.sentences(text)):
        best = None
        for take in range(N):
            torch.manual_seed(1000 * k + take)
            wav = eng._generate(sent, "default", 1.0, {"temperature": TEMP})
            sf.write("/tmp/take.wav", wav, eng.sample_rate)
            segs, _ = asr.transcribe("/tmp/take.wav", language="ar", beam_size=5)
            heard = " ".join(s.text for s in segs)
            c = cer(heard, sent)
            print(sid, k, take, round(c, 3), heard, flush=True)
            if best is None or c < best[0]:
                best = (c, wav, heard)
            if c < 0.12:
                break
        report.setdefault(sid, []).append({"sentence": sent, "cer": round(best[0], 3), "heard": best[2]})
        pieces.append(np.zeros(int(0.22 * eng.sample_rate), dtype=np.float32))
        pieces.append(best[1].astype(np.float32))
    audio = np.concatenate(pieces[1:])
    sf.write(out / f"lahgtna_{sid}.flac", audio, eng.sample_rate)
json.dump(report, open(out / "lahgtna_report.json", "w"), ensure_ascii=False, indent=1)

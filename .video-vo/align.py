"""Transcribe each voiceover clip with word timestamps (check intelligibility + caption timing)."""
import glob, json, os
from faster_whisper import WhisperModel

m = WhisperModel("large-v3-turbo", device="cpu", compute_type="int8")
out = {}
for f in sorted(glob.glob(".video-vo/out/[0-9]*.flac")):
    segs, _ = m.transcribe(f, language="ar", word_timestamps=True, beam_size=5)
    words = [{"w": w.word.strip(), "s": round(w.start, 3), "e": round(w.end, 3)} for s in segs for w in s.words]
    out[os.path.basename(f)[:-5]] = words
    print(os.path.basename(f), " ".join(w["w"] for w in words))
json.dump(out, open(".video-vo/out/words.json", "w"), ensure_ascii=False, indent=1)

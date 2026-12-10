"""Whisper word timestamps for every clip matching a glob (argv[1]) -> argv[2]."""
import glob, json, os, sys
from faster_whisper import WhisperModel
m = WhisperModel("large-v3-turbo", device="cpu", compute_type="int8")
out = {}
for f in sorted(glob.glob(sys.argv[1])):
    segs, _ = m.transcribe(f, language="ar", word_timestamps=True, beam_size=5)
    words = [{"w": w.word.strip(), "s": round(w.start, 3), "e": round(w.end, 3)} for s in segs for w in s.words]
    out[os.path.splitext(os.path.basename(f))[0]] = words
    print(os.path.basename(f), " ".join(w["w"] for w in words))
json.dump(out, open(sys.argv[2], "w"), ensure_ascii=False, indent=1)

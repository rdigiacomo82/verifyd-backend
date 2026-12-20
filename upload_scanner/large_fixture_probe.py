"""One-shot synthetic large-file engine probe. No customer files or ingress.
Does not change the existing 32 MiB production admission candidate.
"""
from pathlib import Path
import tempfile
import time
import wave
import zipfile

from upload_scanner.staging_runtime import EICAR

MIB=1024*1024

def make_wave(path, size):
    # PCM silence, a structurally valid WAV with exact streaming data size.
    frames = (size - 44) // 4
    with wave.open(str(path), "wb") as out:
        out.setnchannels(2)
        out.setsampwidth(2)
        out.setframerate(48000)
        out.setnframes(frames)
        zero = b"\0" * MIB
        remaining=frames*4
        while remaining:
            block=zero[:min(remaining,len(zero))]
            out.writeframesraw(block)
            remaining-=len(block)
    assert path.stat().st_size == size
    with wave.open(str(path),"rb") as f:
        assert f.getnframes()==frames and f.getnchannels()==2

def inspect(path):
    # Exercise the exact dormant whole-file worker implementation.
    from upload_scanner.service import scan_file_large
    return scan_file_large(path)

def run():
    with tempfile.TemporaryDirectory(prefix="verifyd-large-synthetic-") as d:
        root=Path(d)
        for mib in (33,200,250,500):
            path=root/"fixture.wav"
            make_wave(path,mib*MIB)
            start=time.monotonic()
            verdict=inspect(path)
            print(f"VERIFYD_LARGE_FIXTURE {mib}MiB WAV {verdict} seconds={time.monotonic()-start:.1f}",flush=True)
            path.unlink()
            if verdict!="no_detection":
                raise RuntimeError("large benign WAV not admitted")
        # Whole archive, not independent chunks, with harmless standard test
        # signature in a separate member after a 33 MiB WAV member.
        wav=root/"fixture.wav"; make_wave(wav,33*MIB)
        archive=root/"fixture.zip"
        with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_STORED) as z:
            z.write(wav,"synthetic.wav")
            z.writestr("signature.test", EICAR)
        start=time.monotonic()
        verdict=inspect(archive)
        print(f"VERIFYD_LARGE_FIXTURE archive-above-32MiB {verdict} seconds={time.monotonic()-start:.1f}",flush=True)
        if verdict!="blocked":
            raise RuntimeError("large archive test signature not blocked")
    print("VERIFYD_LARGE_FIXTURE_PASS four WAV sizes and archive detection",flush=True)

if __name__ == "__main__":
    run()


"""Audio chunking, matching the protocol Baseten uses (and vLLM's default).

vLLM's transcription endpoint decodes the whole upload, cuts it into fixed
`chunk_length`-second pieces (30 s for Qwen3-ASR), runs each piece as its own engine
request, and concatenates the texts.  No overlap; no cross-chunk context.

That is what makes their throughput numbers what they are: a 30 s window is ~390
audio tokens, so each generated token re-reads a ~390-token KV cache instead of a
3,900-token one.

We keep the same geometry by default and expose the length as a knob, because
accuracy and speed trade directly against it.
"""
import numpy as np

SR = 16000
CHUNK_SECONDS = 30


def split_chunks(wav: np.ndarray, seconds: float = CHUNK_SECONDS):
    """Cut a mono 16 kHz waveform into fixed pieces.  The last piece may be short."""
    n = int(round(seconds * SR))
    if len(wav) <= n:
        return [wav]
    return [wav[i:i + n] for i in range(0, len(wav), n)]


def join_texts(texts):
    """vLLM concatenates chunk transcripts with a single space."""
    return " ".join(t.strip() for t in texts if t.strip())

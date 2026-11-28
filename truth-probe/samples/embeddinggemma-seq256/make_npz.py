"""Builds inputs.npz / reference.npz for embeddinggemma-300M_seq256_mixed-precision.tflite.

inputs.npz     text_batch  int32 [8, 256]   8 short Korean/English texts, tokenized, zero-padded
reference.npz  encodings   float32 [8, 768]  the same file run with LiteRT CPU on a desktop

The reference comes from the same .tflite on a desktop CPU, so it catches device-specific
errors (GPU/NPU, a different CPU path) but not conversion errors. For those, write the
original PyTorch model's outputs to reference.npz instead.

Usage:
  pip install ai-edge-litert tokenizers numpy
  python make_npz.py MODEL.tflite TOKENIZER.json
  # TOKENIZER.json: tokenizer.json from huggingface.co/google/embeddinggemma-300m
"""
import sys

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from tokenizers import Tokenizer

TEXTS = [
    "task: search result | query: how long is free parking with validation?",
    "title: none | text: Parking validated for 2 hours at Maple Plaza. Lost tickets are charged the daily maximum.",
    "task: search result | query: 환불 가능한가요?",
    "title: none | text: 이 상품은 개봉 후 환불이 불가능합니다. 교환은 7일 이내에 가능합니다.",
    "task: search result | query: what time does the pharmacy close on Sunday?",
    "title: none | text: Pharmacy hours: Mon-Fri 9am-9pm, Sat 10am-6pm, Sun closed.",
    "task: search result | query: 와이파이 비밀번호",
    "title: none | text: 게스트 Wi-Fi 이름은 CAFE_GUEST, 비밀번호는 카운터에 문의하세요.",
]
SEQ = 256


def main(model_path: str, tokenizer_path: str) -> None:
    tok = Tokenizer.from_file(tokenizer_path)
    bos, eos = tok.token_to_id("<bos>"), tok.token_to_id("<eos>")
    ids = np.zeros((len(TEXTS), SEQ), dtype=np.int32)  # <pad> is 0
    for i, text in enumerate(TEXTS):
        e = tok.encode(text).ids
        if e[0] != bos:
            e = [bos] + e
        if e[-1] != eos:
            e = e + [eos]
        ids[i, : len(e)] = e[:SEQ]

    runner = Interpreter(model_path=model_path).get_signature_runner("embed_256")
    out = np.stack([runner(text_batch=ids[i : i + 1])["encodings"][0] for i in range(len(TEXTS))])
    np.savez("inputs.npz", text_batch=ids)
    np.savez("reference.npz", encodings=out.astype(np.float32))
    print("inputs", ids.shape, "reference", out.shape)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

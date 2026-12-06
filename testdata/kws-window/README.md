# Matched-token probability regression

These tiny scripted ONNX models exercise the real sherpa-onnx native decoder.
They do not recognize speech and are not a real-audio acceptance test.

The encoder passes through cache tensors and emits a frame counter. The decoder
outputs zeros. The joiner emits a fixed token/probability sequence, forcing a
non-root fail-link transition for keyword `x iao ai t ong x ue` at threshold 0.8.
The test uses one active path for deterministic scoring; production beam width
and keyword variants are independent and remain unchanged.

* `miss`: stale prefix 0.44, seven matched tokens 0.85. Old head mean 0.7914
  rejects; correct tail mean 0.85 accepts.
* `false_accept`: stale prefix 0.99, six matched tokens 0.85, final token 0.44.
  Old head mean 0.87 accepts; correct tail mean 0.7914 rejects.

Both cases fail with native 1.13.3 (330609da) and pass with 2.0.2 (5d2bd37d).
The positive case also asserts that Axion's token/timestamp/JSON API survives.
The original upstream issue and fix: https://github.com/k2-fsa/sherpa-onnx/pull/3998

To regenerate, install numpy and onnx, then run `python generate.py PATH_TO_ENCODER`.
The template is `encoder-epoch-13-avg-2-chunk-16-left-64.onnx` from
`sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20`. Only its interface metadata is
used; no acoustic weights are included in these fixtures.

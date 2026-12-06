# Introduction

This repo contains the Go package of [sherpa-onnx][sherpa-onnx] for Windows.

[sherpa-onnx]: https://github.com/k2-fsa/sherpa-onnx


Axion release `v2.0.2-axion.1` uses upstream sherpa-onnx v2.0.2 native assets unchanged, including the matched-token acoustic-threshold fix (k2-fsa/sherpa-onnx#3998). The Go module is `github.com/axion-box/sherpa-onnx-go-windows/v2`. It retains the existing Axion keyword Tokens, Timestamps, StartTime and Json result fields. Consumers must migrate the import path to /v2; no replacement directive is required.

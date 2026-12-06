package sherpa_onnx_test

import (
	sherpa "github.com/axion-box/sherpa-onnx-go-windows/v2"
	"os"
	"path/filepath"
	"testing"
)

// TestKeywordMatchedProbabilityWindow drives real native decoding through a
// non-root fail-link transition with scripted acoustic probabilities.
// It must accept strong matched tokens despite a weak stale prefix, and reject
// a weak match even when a strong stale prefix would lift the old head average.
func TestKeywordMatchedProbabilityWindow(t *testing.T) {
	dir := os.Getenv("KWS_WINDOW_FIXTURE")
	if dir == "" {
		dir = filepath.Join("testdata", "kws-window")
	}
	t.Logf("native version=%s git=%s", sherpa.GetVersion(), sherpa.GetGitSha1())
	for _, tc := range []struct {
		name string
		want bool
	}{{"miss", true}, {"false_accept", false}} {
		t.Run(tc.name, func(t *testing.T) {
			config := sherpa.KeywordSpotterConfig{}
			config.FeatConfig.SampleRate = 16000
			config.FeatConfig.FeatureDim = 80
			config.ModelConfig.Transducer.Encoder = filepath.Join(dir, "encoder.onnx")
			config.ModelConfig.Transducer.Decoder = filepath.Join(dir, "decoder.onnx")
			config.ModelConfig.Transducer.Joiner = filepath.Join(dir, "joiner_"+tc.name+".onnx")
			config.ModelConfig.Tokens = filepath.Join(dir, "tokens.txt")
			config.ModelConfig.NumThreads = 1
			config.ModelConfig.Provider = "cpu"
			config.MaxActivePaths = 1
			config.KeywordsFile = filepath.Join(dir, "keywords.txt")
			config.KeywordsScore = 1.5
			config.KeywordsThreshold = .8
			spotter := sherpa.NewKeywordSpotter(&config)
			if spotter == nil {
				t.Fatal("create scripted keyword spotter")
			}
			defer sherpa.DeleteKeywordSpotter(spotter)
			stream := sherpa.NewKeywordStream(spotter)
			defer sherpa.DeleteOnlineStream(stream)
			stream.AcceptWaveform(16000, make([]float32, 32000))
			hit := false
			for spotter.IsReady(stream) {
				spotter.Decode(stream)
				result := spotter.GetResult(stream)
				if result.Keyword != "" {
					hit = true
					t.Logf("matched=%q tokens=%v timestamps=%v start=%v", result.Keyword, result.Tokens, result.Timestamps, result.StartTime)
					if len(result.Tokens) != 7 || len(result.Timestamps) != 7 || result.Json == "" {
						t.Fatalf("lost keyword timing API: %+v", result)
					}
					break
				}
			}
			if hit != tc.want {
				t.Fatalf("emitted=%v want %v; matched-token probability window is incorrect", hit, tc.want)
			}
		})
	}
}

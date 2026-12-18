package main

import (
	"encoding/base64"
	"math"
	"os"
	"testing"

	"google.golang.org/protobuf/encoding/protowire"
)

func encodeSearchResults(errCode int64, reason string, ids []int64, scores []float32) []byte {
	var statusBytes []byte
	if errCode != 0 {
		statusBytes = protowire.AppendTag(statusBytes, 1, protowire.VarintType)
		statusBytes = protowire.AppendVarint(statusBytes, uint64(errCode))
	}
	if reason != "" {
		statusBytes = protowire.AppendTag(statusBytes, 2, protowire.BytesType)
		statusBytes = protowire.AppendString(statusBytes, reason)
	}

	var packedIDs []byte
	for _, id := range ids {
		packedIDs = protowire.AppendVarint(packedIDs, uint64(id))
	}
	var longArr []byte
	longArr = protowire.AppendTag(longArr, 1, protowire.BytesType)
	longArr = protowire.AppendBytes(longArr, packedIDs)

	var idsMsg []byte
	idsMsg = protowire.AppendTag(idsMsg, 1, protowire.BytesType)
	idsMsg = protowire.AppendBytes(idsMsg, longArr)

	var packedScores []byte
	for _, sc := range scores {
		packedScores = protowire.AppendFixed32(packedScores, math.Float32bits(sc))
	}

	var resData []byte
	resData = protowire.AppendTag(resData, 4, protowire.BytesType)
	resData = protowire.AppendBytes(resData, packedScores)
	resData = protowire.AppendTag(resData, 5, protowire.BytesType)
	resData = protowire.AppendBytes(resData, idsMsg)

	var out []byte
	out = protowire.AppendTag(out, 1, protowire.BytesType)
	out = protowire.AppendBytes(out, statusBytes)
	out = protowire.AppendTag(out, 2, protowire.BytesType)
	out = protowire.AppendBytes(out, resData)
	return out
}

func TestDecodeSearchResultsPacked(t *testing.T) {
	ids := make([]int64, 10)
	scores := make([]float32, 10)
	for i := 0; i < 10; i++ {
		ids[i] = int64(100000 + i*7)
		scores[i] = float32(i) * 1.25
	}
	raw := encodeSearchResults(0, "", ids, scores)
	st, detail, hits := decodeSearchResults(raw)
	if st != "ok" {
		t.Fatalf("expected ok, got %s (%s)", st, detail)
	}
	if len(hits) != 10 {
		t.Fatalf("expected 10 hits, got %d", len(hits))
	}
	for i := 0; i < 10; i++ {
		if hits[i][0] != float64(ids[i]) || math.Abs(hits[i][1]-float64(scores[i])) > 1e-5 {
			t.Fatalf("hit[%d] = %v, want [%v, %v]", i, hits[i], ids[i], scores[i])
		}
	}
}

func TestDecodeSearchResultsErrors(t *testing.T) {
	ids := []int64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
	scores := make([]float32, 10)

	st, _, _ := decodeSearchResults(encodeSearchResults(1, "boom", ids, scores))
	if st != "error" {
		t.Fatalf("expected error on non-zero status, got %s", st)
	}

	dupIDs := []int64{1, 2, 3, 4, 5, 6, 7, 8, 9, 9}
	st, _, _ = decodeSearchResults(encodeSearchResults(0, "", dupIDs, scores))
	if st != "error" {
		t.Fatalf("expected error on duplicate hit ID, got %s", st)
	}
}

func TestDecodeSearchResultsFromEnv(t *testing.T) {
	b64 := os.Getenv("TEST_SEARCH_RESULTS_B64")
	if b64 == "" {
		t.Skip("optional live fixture env var TEST_SEARCH_RESULTS_B64 not set")
	}
	raw, err := base64.StdEncoding.DecodeString(b64)
	if err != nil {
		t.Fatalf("b64 decode: %v", err)
	}
	st, detail, hits := decodeSearchResults(raw)
	if st != "ok" || len(hits) != 10 {
		t.Fatalf("expected ok with 10 hits, got %s (%s) len=%d", st, detail, len(hits))
	}
}

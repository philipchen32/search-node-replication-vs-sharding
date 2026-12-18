// Replays a prepared Milvus gRPC Search trace on the generator's monotonic clock.
// Mirrors opensearch-driver.go pacing, abort rules, and output schema while
// sending pre-serialized SearchRequest protobuf bytes over pooled gRPC channels.
package main

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"runtime"
	"sync"
	"sync/atomic"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/encoding"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/encoding/protowire"
)

const searchMethod = "/milvus.proto.milvus.MilvusService/Search"

type rawBytes []byte

type rawCodec struct{}

func (rawCodec) Marshal(v any) ([]byte, error) {
	b, ok := v.(rawBytes)
	if !ok {
		return nil, fmt.Errorf("rawCodec: unexpected marshal type %T", v)
	}
	return b, nil
}

func (rawCodec) Unmarshal(data []byte, v any) error {
	p, ok := v.(*rawBytes)
	if !ok {
		return fmt.Errorf("rawCodec: unexpected unmarshal type %T", v)
	}
	cp := make([]byte, len(data))
	copy(cp, data)
	*p = cp
	return nil
}

func (rawCodec) Name() string { return "proto" }

var _ encoding.Codec = rawCodec{}

type arrival struct {
	Offset    int64 `json:"offset_ns"`
	Query     int   `json:"query_id"`
	Expensive bool  `json:"expensive"`
}

type input struct {
	Target    string         `json:"target"`
	Targets   []string       `json:"targets"`
	Timeout   float64        `json:"timeout"`
	Rate      float64        `json:"rate"`
	Limit     int            `json:"limit"`
	Conns     int            `json:"conns"`
	Trace     []arrival      `json:"trace"`
	Cheap     map[int]string `json:"cheap"`
	Expensive map[int]string `json:"expensive"`
}

type result struct {
	Sent      int64        `json:"sent_ns"`
	Completed int64        `json:"completed_ns"`
	Status    string       `json:"status"`
	Error     string       `json:"error,omitempty"`
	Hits      [][2]float64 `json:"hits,omitempty"`
}

func decodeStatus(b []byte) (errCode int64, code int64, reason string, err error) {
	for len(b) > 0 {
		num, typ, n := protowire.ConsumeTag(b)
		if n < 0 {
			return 0, 0, "", protowire.ParseError(n)
		}
		b = b[n:]
		switch num {
		case 1: // error_code enum (varint)
			v, m := protowire.ConsumeVarint(b)
			if m < 0 {
				return 0, 0, "", protowire.ParseError(m)
			}
			errCode = int64(v)
			b = b[m:]
		case 2: // reason string
			s, m := protowire.ConsumeString(b)
			if m < 0 {
				return 0, 0, "", protowire.ParseError(m)
			}
			reason = s
			b = b[m:]
		case 3: // code int32 (varint)
			v, m := protowire.ConsumeVarint(b)
			if m < 0 {
				return 0, 0, "", protowire.ParseError(m)
			}
			code = int64(v)
			b = b[m:]
		default:
			m := protowire.ConsumeFieldValue(num, typ, b)
			if m < 0 {
				return 0, 0, "", protowire.ParseError(m)
			}
			b = b[m:]
		}
	}
	return errCode, code, reason, nil
}

func decodeLongArray(b []byte) ([]int64, error) {
	ids := make([]int64, 0, 10)
	for len(b) > 0 {
		num, typ, n := protowire.ConsumeTag(b)
		if n < 0 {
			return nil, protowire.ParseError(n)
		}
		b = b[n:]
		if num == 1 && typ == protowire.BytesType {
			packed, m := protowire.ConsumeBytes(b)
			if m < 0 {
				return nil, protowire.ParseError(m)
			}
			b = b[m:]
			for len(packed) > 0 {
				v, k := protowire.ConsumeVarint(packed)
				if k < 0 {
					return nil, protowire.ParseError(k)
				}
				ids = append(ids, int64(v))
				packed = packed[k:]
			}
		} else if num == 1 && typ == protowire.VarintType {
			v, m := protowire.ConsumeVarint(b)
			if m < 0 {
				return nil, protowire.ParseError(m)
			}
			ids = append(ids, int64(v))
			b = b[m:]
		} else {
			m := protowire.ConsumeFieldValue(num, typ, b)
			if m < 0 {
				return nil, protowire.ParseError(m)
			}
			b = b[m:]
		}
	}
	return ids, nil
}

func decodeIDs(b []byte) ([]int64, error) {
	for len(b) > 0 {
		num, typ, n := protowire.ConsumeTag(b)
		if n < 0 {
			return nil, protowire.ParseError(n)
		}
		b = b[n:]
		if num == 1 && typ == protowire.BytesType {
			raw, m := protowire.ConsumeBytes(b)
			if m < 0 {
				return nil, protowire.ParseError(m)
			}
			return decodeLongArray(raw)
		}
		m := protowire.ConsumeFieldValue(num, typ, b)
		if m < 0 {
			return nil, protowire.ParseError(m)
		}
		b = b[m:]
	}
	return nil, nil
}

func decodeResultData(b []byte) ([]int64, []float32, error) {
	var ids []int64
	scores := make([]float32, 0, 10)
	for len(b) > 0 {
		num, typ, n := protowire.ConsumeTag(b)
		if n < 0 {
			return nil, nil, protowire.ParseError(n)
		}
		b = b[n:]
		switch {
		case num == 4 && typ == protowire.BytesType:
			packed, m := protowire.ConsumeBytes(b)
			if m < 0 {
				return nil, nil, protowire.ParseError(m)
			}
			b = b[m:]
			for len(packed) > 0 {
				v, k := protowire.ConsumeFixed32(packed)
				if k < 0 {
					return nil, nil, protowire.ParseError(k)
				}
				scores = append(scores, math.Float32frombits(v))
				packed = packed[k:]
			}
		case num == 4 && typ == protowire.Fixed32Type:
			v, m := protowire.ConsumeFixed32(b)
			if m < 0 {
				return nil, nil, protowire.ParseError(m)
			}
			scores = append(scores, math.Float32frombits(v))
			b = b[m:]
		case num == 5 && typ == protowire.BytesType:
			raw, m := protowire.ConsumeBytes(b)
			if m < 0 {
				return nil, nil, protowire.ParseError(m)
			}
			b = b[m:]
			parsed, err := decodeIDs(raw)
			if err != nil {
				return nil, nil, err
			}
			ids = parsed
		default:
			m := protowire.ConsumeFieldValue(num, typ, b)
			if m < 0 {
				return nil, nil, protowire.ParseError(m)
			}
			b = b[m:]
		}
	}
	return ids, scores, nil
}

func decodeSearchResults(b []byte) (statusStr string, detail string, hits [][2]float64) {
	var ids []int64
	var scores []float32
	for len(b) > 0 {
		num, typ, n := protowire.ConsumeTag(b)
		if n < 0 {
			return "error", protowire.ParseError(n).Error(), nil
		}
		b = b[n:]
		switch {
		case num == 1 && typ == protowire.BytesType:
			raw, m := protowire.ConsumeBytes(b)
			if m < 0 {
				return "error", protowire.ParseError(m).Error(), nil
			}
			b = b[m:]
			errCode, code, reason, err := decodeStatus(raw)
			if err != nil {
				return "error", err.Error(), nil
			}
			if errCode != 0 || code != 0 {
				return "error", fmt.Sprintf("milvus status err=%d code=%d reason=%s", errCode, code, reason), nil
			}
		case num == 2 && typ == protowire.BytesType:
			raw, m := protowire.ConsumeBytes(b)
			if m < 0 {
				return "error", protowire.ParseError(m).Error(), nil
			}
			b = b[m:]
			var err error
			ids, scores, err = decodeResultData(raw)
			if err != nil {
				return "error", err.Error(), nil
			}
		default:
			m := protowire.ConsumeFieldValue(num, typ, b)
			if m < 0 {
				return "error", protowire.ParseError(m).Error(), nil
			}
			b = b[m:]
		}
	}
	if len(ids) != 10 || len(scores) != 10 {
		return "error", fmt.Sprintf("expected 10 hits, got ids=%d scores=%d", len(ids), len(scores)), nil
	}
	hits = make([][2]float64, 0, 10)
	seen := make(map[int64]bool, 10)
	for i := 0; i < 10; i++ {
		if seen[ids[i]] {
			return "error", "duplicate hit ID", nil
		}
		seen[ids[i]] = true
		hits = append(hits, [2]float64{float64(ids[i]), float64(scores[i])})
	}
	return "ok", "", hits
}

func decodePayloadMap(src map[int]string) (map[int]rawBytes, error) {
	out := make(map[int]rawBytes, len(src))
	for k, v := range src {
		b, err := base64.StdEncoding.DecodeString(v)
		if err != nil {
			return nil, fmt.Errorf("decode payload %d: %w", k, err)
		}
		out[k] = rawBytes(b)
	}
	return out, nil
}

func searchRPC(conn *grpc.ClientConn, payload rawBytes, timeout time.Duration) (string, string, [][2]float64) {
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()
	var resp rawBytes
	err := conn.Invoke(ctx, searchMethod, payload, &resp, grpc.ForceCodec(rawCodec{}))
	if err != nil {
		st, ok := status.FromError(err)
		if ok && st.Code() == codes.DeadlineExceeded {
			return "timeout", err.Error(), nil
		}
		return "error", err.Error(), nil
	}
	return decodeSearchResults(resp)
}

func run(config input) error {
	cheap, err := decodePayloadMap(config.Cheap)
	if err != nil {
		return err
	}
	expensive, err := decodePayloadMap(config.Expensive)
	if err != nil {
		return err
	}
	for _, e := range config.Trace {
		payloads := cheap
		if e.Expensive {
			payloads = expensive
		}
		if len(payloads[e.Query]) == 0 {
			return fmt.Errorf("missing prepared payload for query %d", e.Query)
		}
	}

	targets := config.Targets
	if len(targets) == 0 && config.Target != "" {
		targets = []string{config.Target}
	}
	if len(targets) == 0 {
		return fmt.Errorf("no target provided")
	}
	numConns := config.Conns
	if numConns <= 0 {
		numConns = 8
	}
	if numConns < len(targets) {
		numConns = len(targets)
	}
	conns := make([]*grpc.ClientConn, numConns)
	for i := 0; i < numConns; i++ {
		target := targets[i%len(targets)]
		conn, err := grpc.NewClient(
			target,
			grpc.WithTransportCredentials(insecure.NewCredentials()),
			grpc.WithDisableRetry(),
			grpc.WithInitialWindowSize(1<<20),
			grpc.WithInitialConnWindowSize(4<<20),
		)
		if err != nil {
			for j := 0; j < i; j++ {
				conns[j].Close()
			}
			return err
		}
		conns[i] = conn
	}
	defer func() {
		for _, c := range conns {
			c.Close()
		}
	}()

	// Warm TCP/HTTP2 connections before starting timed schedule.
	timeout := time.Duration(config.Timeout * float64(time.Second))
	if len(config.Trace) > 0 {
		first := cheap[config.Trace[0].Query]
		if config.Trace[0].Expensive {
			first = expensive[config.Trace[0].Query]
		}
		for _, c := range conns {
			st, detail, _ := searchRPC(c, first, timeout)
			if st != "ok" {
				return fmt.Errorf("connection warmup failed: %s (%s)", st, detail)
			}
		}
	}

	rows := make([]result, len(config.Trace))
	const spin = int64(150 * time.Microsecond)
	failures := make(chan int64, config.Limit)
	slots := make(chan struct{}, config.Limit)
	var requests sync.WaitGroup
	var recent []int64
	var rr atomic.Uint64
	abort := ""
	nextCheck := int64(time.Second)
	origin := monotonic() + int64(100*time.Millisecond)

	for i, event := range config.Trace {
		planned := origin + event.Offset
		if abort == "" {
			if remaining := planned - monotonic() - spin; remaining > 0 {
				time.Sleep(time.Duration(remaining))
			}
			for monotonic() < planned {
			}
			for len(failures) > 0 {
				recent = append(recent, <-failures)
			}
			if float64(len(slots)) > 5*config.Rate {
				abort = "backlog exceeded five seconds of offered traffic"
			}
			if event.Offset >= nextCheck {
				nextCheck += int64(time.Second)
				if event.Offset >= int64(30*time.Second) {
					kept := recent[:0]
					for _, completed := range recent {
						if completed >= planned-int64(30*time.Second) {
							kept = append(kept, completed)
						}
					}
					recent = kept
					if float64(len(recent)) > .05*30*config.Rate {
						abort = "over 5% errors in the last 30 seconds"
					}
				}
			}
		}
		if abort != "" || len(slots) >= config.Limit {
			detail := abort
			completed := max(planned, monotonic())
			if abort == "" {
				detail = "client concurrency ceiling"
				recent = append(recent, completed)
			}
			rows[i] = result{Completed: completed, Status: "dropped", Error: detail}
			continue
		}
		payloads := cheap
		if event.Expensive {
			payloads = expensive
		}
		conn := conns[rr.Add(1)%uint64(numConns)]
		slots <- struct{}{}
		requests.Add(1)
		go func(row *result, payload rawBytes, c *grpc.ClientConn) {
			defer requests.Done()
			row.Sent = monotonic()
			row.Status, row.Error, row.Hits = searchRPC(c, payload, timeout)
			row.Completed = monotonic()
			if row.Status != "ok" {
				select {
				case failures <- row.Completed:
				default:
				}
			}
			<-slots
		}(&rows[i], payloads[event.Query], conn)
	}
	requests.Wait()
	return json.NewEncoder(os.Stdout).Encode(struct {
		Origin int64    `json:"origin_ns"`
		Abort  string   `json:"abort"`
		Rows   []result `json:"rows"`
	}{origin, abort, rows})
}

func main() {
	// Use all available CPUs on the dedicated generator host.
	runtime.GOMAXPROCS(0)
	var config input
	err := json.NewDecoder(os.Stdin).Decode(&config)
	if err == nil {
		err = run(config)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

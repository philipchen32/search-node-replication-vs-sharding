//go:build linux

// Replays a prepared OpenSearch trace on the generator's monotonic clock.
package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"os"
	"runtime"
	"strconv"
	"sync"
	"syscall"
	"time"
	"unsafe"
)

type arrival struct {
	Offset    int64 `json:"offset_ns"`
	Query     int   `json:"query_id"`
	Expensive bool  `json:"expensive"`
}

type input struct {
	URL       string
	Timeout   float64
	Rate      float64
	Limit     int
	Trace     []arrival
	Cheap     map[int]json.RawMessage
	Expensive map[int]json.RawMessage
}

type result struct {
	Sent      int64        `json:"sent_ns"`
	Completed int64        `json:"completed_ns"`
	Status    string       `json:"status"`
	Error     string       `json:"error,omitempty"`
	Hits      [][2]float64 `json:"hits,omitempty"`
}

func monotonic() int64 {
	var ts syscall.Timespec
	_, _, errno := syscall.Syscall(syscall.SYS_CLOCK_GETTIME, 1, uintptr(unsafe.Pointer(&ts)), 0)
	if errno != 0 {
		panic(errno)
	}
	return ts.Nano()
}

func search(client *http.Client, url string, body []byte) (status string, detail string, hits [][2]float64) {
	request, err := http.NewRequest(http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return "error", err.Error(), nil
	}
	request.GetBody = nil // A measured request may only be sent once.
	request.Header.Set("Content-Type", "application/json")
	response, err := client.Do(request)
	if err != nil {
		var networkError net.Error
		if errors.As(err, &networkError) && networkError.Timeout() {
			return "timeout", err.Error(), nil
		}
		return "error", err.Error(), nil
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		return "error", response.Status, nil
	}
	var parsed struct {
		Timeout bool `json:"timed_out"`
		Shards  struct {
			Failed int `json:"failed"`
		} `json:"_shards"`
		Hits struct {
			List []struct {
				ID    string  `json:"_id"`
				Score float64 `json:"_score"`
			} `json:"hits"`
		} `json:"hits"`
	}
	if err := json.NewDecoder(response.Body).Decode(&parsed); err != nil {
		var networkError net.Error
		if errors.As(err, &networkError) && networkError.Timeout() {
			return "timeout", err.Error(), nil
		}
		return "error", err.Error(), nil
	}
	if parsed.Timeout {
		return "timeout", "OpenSearch server timeout", nil
	}
	if parsed.Shards.Failed != 0 {
		return "error", "OpenSearch shard failure", nil
	}
	if len(parsed.Hits.List) != 10 {
		return "error", "expected ten hits", nil
	}
	hits = make([][2]float64, 0, 10)
	seen := make(map[int]bool, 10)
	for _, hit := range parsed.Hits.List {
		id, err := strconv.Atoi(hit.ID)
		if err != nil || seen[id] {
			return "error", "invalid or duplicate hit ID", nil
		}
		seen[id] = true
		hits = append(hits, [2]float64{float64(id), hit.Score})
	}
	return "ok", "", hits
}

func run(config input) error {
	transport := &http.Transport{MaxIdleConns: config.Limit, MaxIdleConnsPerHost: config.Limit,
		IdleConnTimeout: 90 * time.Second}
	defer transport.CloseIdleConnections()
	client := &http.Client{Transport: transport, Timeout: time.Duration(config.Timeout * float64(time.Second)),
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
	rows := make([]result, len(config.Trace))
	for _, e := range config.Trace {
		payloads := config.Cheap
		if e.Expensive {
			payloads = config.Expensive
		}
		if len(payloads[e.Query]) == 0 {
			return fmt.Errorf("missing prepared payload for query %d", e.Query)
		}
	}

	// Reserve a small part of each gap for precise dispatch. The generator
	// has its own host and the counter sampler runs on the other vCPU.
	const spin = int64(150 * time.Microsecond)
	failures := make(chan int64, config.Limit)
	slots := make(chan struct{}, config.Limit)
	var requests sync.WaitGroup
	var recent []int64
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
		payloads := config.Cheap
		if event.Expensive {
			payloads = config.Expensive
		}
		slots <- struct{}{}
		requests.Add(1)
		go func(row *result, payload []byte) {
			defer requests.Done()
			row.Sent = monotonic()
			row.Status, row.Error, row.Hits = search(client, config.URL, payload)
			row.Completed = monotonic()
			if row.Status != "ok" {
				select {
				case failures <- row.Completed:
				default:
					// A full error buffer already covers an entire in-flight batch.
				}
			}
			<-slots
		}(&rows[i], payloads[event.Query])
	}
	requests.Wait()
	return json.NewEncoder(os.Stdout).Encode(struct {
		Origin int64    `json:"origin_ns"`
		Abort  string   `json:"abort"`
		Rows   []result `json:"rows"`
	}{origin, abort, rows})
}

func main() {
	// All request bodies and the output slots are allocated before pacing.
	runtime.GOMAXPROCS(2)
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

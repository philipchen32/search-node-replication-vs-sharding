//go:build !linux

package main

import "time"

var startTime = time.Now()

func monotonic() int64 {
	return time.Since(startTime).Nanoseconds()
}

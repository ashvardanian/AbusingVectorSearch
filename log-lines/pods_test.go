// Tests of the pod reader against a local HTTP server that stands in for a cluster.
//
// File: log-lines/pods_test.go
// Author: Ash Vardanian
// Date: December 24, 2026

package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	core "k8s.io/api/core/v1"
	meta "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes"
	typed "k8s.io/client-go/kubernetes/typed/core/v1"
	"k8s.io/client-go/rest"
)

// servePodLogs answers for a namespace with some pods, whose logs the handler writes.
func servePodLogs(t *testing.T, logs http.HandlerFunc, names ...string) typed.PodInterface {
	t.Helper()
	pods := core.PodList{TypeMeta: meta.TypeMeta{Kind: "PodList", APIVersion: "v1"}}
	for _, name := range names {
		pods.Items = append(pods.Items, core.Pod{
			ObjectMeta: meta.ObjectMeta{Name: name},
			Spec:       core.PodSpec{Containers: []core.Container{{Name: "main"}}},
		})
	}
	routes := http.NewServeMux()
	routes.HandleFunc("GET /api/v1/namespaces/shop/pods", func(response http.ResponseWriter, request *http.Request) {
		if selector := request.URL.Query().Get("labelSelector"); selector != "app=web" {
			t.Errorf("the selector was %q", selector)
		}
		response.Header().Set("Content-Type", "application/json")
		if err := json.NewEncoder(response).Encode(pods); err != nil {
			t.Error(err)
		}
	})
	routes.HandleFunc("GET /api/v1/namespaces/shop/pods/{pod}/log", logs)
	server := httptest.NewServer(routes)
	t.Cleanup(server.Close)
	client, err := kubernetes.NewForConfig(&rest.Config{Host: server.URL})
	if err != nil {
		t.Fatal(err)
	}
	return client.CoreV1().Pods("shop")
}

func groupPodLines(
	ctx context.Context, t *testing.T, pods typed.PodInterface, options podLogOptions,
) (string, []lineGroup, error) {
	t.Helper()
	memory, err := openGraphWalk()
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := memory.close(); err != nil {
			t.Error(err)
		}
	}()
	batches := make(chan lineBatch)
	if err := sendPodLines(ctx, pods, options, batches); err != nil {
		t.Fatal(err)
	}
	var output bytes.Buffer
	found, err := groupArrivingLines(batches, &output, memory, 0.21, 0)
	return output.String(), found, err
}

func TestReplicasShareGroups(t *testing.T) {
	const lines = 1000
	logs := func(response http.ResponseWriter, request *http.Request) {
		if since := request.URL.Query().Get("sinceSeconds"); since != "300" {
			t.Errorf("asked for the last %q seconds", since)
		}
		for line := range lines {
			if _, err := fmt.Fprintf(response, "GET /cart/%d took %d ms\n", line, line%7); err != nil {
				t.Error(err)
			}
		}
		if request.PathValue("pod") == "web-2" {
			if _, err := fmt.Fprint(response, "disk sda1 remounted read-only"); err != nil {
				t.Error(err)
			}
		}
	}
	pods := servePodLogs(t, logs, "web-1", "web-2", "web-3")
	options := podLogOptions{selector: "app=web", since: 5 * time.Minute}
	output, groups, err := groupPodLines(t.Context(), t, pods, options)
	if err != nil {
		t.Fatal(err)
	}
	if len(groups) != 2 || groups[0].count != 3*lines || groups[1].count != 1 {
		t.Errorf("the groups are %+v", groups)
	}
	if !strings.Contains(output, "web-2 line 1001 is new") {
		t.Errorf("the output is %q", output)
	}
}

func TestFailedPodLeavesOthers(t *testing.T) {
	logs := func(response http.ResponseWriter, request *http.Request) {
		if request.PathValue("pod") == "web-1" {
			http.Error(response, "container is waiting to start", http.StatusBadRequest)
			return
		}
		if _, err := fmt.Fprintln(response, "ready"); err != nil {
			t.Error(err)
		}
	}
	pods := servePodLogs(t, logs, "web-1", "web-2")
	_, groups, err := groupPodLines(t.Context(), t, pods, podLogOptions{selector: "app=web"})
	if err == nil || !strings.Contains(err.Error(), "web-1") {
		t.Errorf("the error is %v", err)
	}
	if len(groups) != 1 {
		t.Errorf("the groups are %+v", groups)
	}
}

func TestInterruptKeepsGroups(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	logs := func(response http.ResponseWriter, request *http.Request) {
		if request.URL.Query().Get("follow") != "true" {
			t.Error("the logs aren't followed")
		}
		if _, err := fmt.Fprintln(response, "ready"); err != nil {
			t.Error(err)
		}
		response.(http.Flusher).Flush()
		time.AfterFunc(100*time.Millisecond, cancel)
		<-request.Context().Done()
	}
	pods := servePodLogs(t, logs, "web-1")
	_, groups, err := groupPodLines(ctx, t, pods, podLogOptions{selector: "app=web", follow: true})
	if err != nil || len(groups) != 1 {
		t.Errorf("the groups are %+v, and the error is %v", groups, err)
	}
}

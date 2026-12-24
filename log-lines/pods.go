// Lines of many Kubernetes pods at once, in the order they arrive. One goroutine reads each
// container, and hands its lines to a single consumer, which owns the index.
//
// File: log-lines/pods.go
// Author: Ash Vardanian
// Date: December 24, 2026

package main

import (
	"context"
	"errors"
	"fmt"
	"math"
	"sync"
	"time"

	core "k8s.io/api/core/v1"
	meta "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes"
	typed "k8s.io/client-go/kubernetes/typed/core/v1"
	"k8s.io/client-go/tools/clientcmd"
)

// podLogOptions pick pods and how much of their logs to read, under the names that kubectl uses.
type podLogOptions struct {
	selector string
	since    time.Duration
	follow   bool
}

// connectToNamespace opens a namespace of a cluster, by default the ones that the kubeconfig names.
func connectToNamespace(kubeContext, namespace string) (typed.PodInterface, error) {
	overrides := clientcmd.ConfigOverrides{CurrentContext: kubeContext}
	overrides.Context.Namespace = namespace
	rules := clientcmd.NewDefaultClientConfigLoadingRules()
	config := clientcmd.NewNonInteractiveDeferredLoadingClientConfig(rules, &overrides)
	namespace, _, err := config.Namespace()
	if err != nil {
		return nil, err
	}
	access, err := config.ClientConfig()
	if err != nil {
		return nil, err
	}
	client, err := kubernetes.NewForConfig(access)
	if err != nil {
		return nil, err
	}
	return client.CoreV1().Pods(namespace), nil
}

// sendPodLines lists the pods once, and starts sending the lines of all their containers.
func sendPodLines(
	ctx context.Context, pods typed.PodInterface, options podLogOptions, batches chan<- lineBatch,
) error {
	found, err := pods.List(ctx, meta.ListOptions{LabelSelector: options.selector})
	if err != nil {
		return err
	}
	if len(found.Items) == 0 {
		return fmt.Errorf("no pods in the namespace match %s", options.selector)
	}
	settings := core.PodLogOptions{Follow: options.follow}
	if options.since > 0 {
		settings.SinceSeconds = new(int64(math.Ceil(options.since.Seconds())))
	}

	var readers sync.WaitGroup
	for _, pod := range found.Items {
		for _, container := range pod.Spec.Containers {
			settings := settings
			settings.Container = container.Name
			readers.Go(func() {
				stream, err := pods.GetLogs(pod.Name, &settings).Stream(ctx)
				if err == nil {
					err = errors.Join(sendWholeLines(pod.Name, stream, batches), stream.Close())
				}
				// An interrupted stream also fails, which is no news
				if err != nil && ctx.Err() == nil {
					batches <- lineBatch{err: fmt.Errorf("%s: %w", pod.Name, err)}
				}
			})
		}
	}
	go func() {
		readers.Wait()
		close(batches)
	}()
	return nil
}

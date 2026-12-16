// MIT License
//
// Copyright (c) 2026 LightSeek Foundation <contact@lightseek.org>
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// Memory-streaming kernel: a[i] = b[i] + s*c[i], split across threads.
//
//   stream <threads> <MiB per array> <passes>
//
// Each thread sweeps its part of the arrays <passes> times and the program
// prints the bandwidth it reached.
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}

typedef struct {
  double *a, *b, *c;
  size_t n;
  long passes;
  double secs;  // sweep time, after first touch
} job_t;

static void *run(void *p) {
  job_t *j = p;
  for (size_t i = 0; i < j->n; i++) {
    j->b[i] = 1.0;
    j->c[i] = 2.0;
    j->a[i] = 0.0;
  }
  double t0 = now();
  for (long k = 0; k < j->passes; k++) {
    double s = 3.0 + (double)k;  // changes every pass, so passes cannot be merged
    for (size_t i = 0; i < j->n; i++) j->a[i] = j->b[i] + s * j->c[i];
  }
  j->secs = now() - t0;
  return NULL;
}

int main(int argc, char **argv) {
  int threads = argc > 1 ? atoi(argv[1]) : 4;
  size_t mib = argc > 2 ? (size_t)atol(argv[2]) : 256;
  long passes = argc > 3 ? atol(argv[3]) : 100;
  if (threads < 1) threads = 1;
  if (threads > 256) threads = 256;
  size_t n = mib * 1024 * 1024 / 8 / (size_t)threads;  // elements per array per thread

  pthread_t th[256];
  job_t jobs[256];
  for (int t = 0; t < threads; t++) {
    jobs[t] = (job_t){malloc(n * 8), malloc(n * 8), malloc(n * 8), n, passes, 0};
    if (!jobs[t].a || !jobs[t].b || !jobs[t].c) {
      fprintf(stderr, "out of memory\n");
      return 1;
    }
    pthread_create(&th[t], NULL, run, &jobs[t]);
  }
  double secs = 0, check = 0;
  for (int t = 0; t < threads; t++) {
    pthread_join(th[t], NULL);
    if (jobs[t].secs > secs) secs = jobs[t].secs;
    check += jobs[t].a[n / 2];
  }
  double bytes = 3.0 * 8.0 * (double)n * threads * passes;
  printf("%.2f GB/s  (%d threads, %zu MiB/array, %ld passes, %.2f s sweep, check %.0f)\n",
         secs > 0 ? bytes / secs / 1e9 : 0.0, threads, mib, passes, secs, check);
  return 0;
}

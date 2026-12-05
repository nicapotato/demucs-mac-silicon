/* dc_subtract_comb on synthetic segments: it must take a frame-locked comb out of a
 * quiet stem, leave ordinary audio alone, and never move energy from a loud part of
 * a segment into a silent part. */
#include "decomb.h"

#include <math.h>
#include <stdint.h>

#define SEGMENT 343980 /* 7.8 s at 44.1 kHz */
#define ROWS 4         /* shaped (2, 2, SEGMENT) to exercise leading axes */

static uint64_t g_rng = 0x9e3779b97f4a7c15ULL;

static double uniform(void) {
  g_rng ^= g_rng << 13;
  g_rng ^= g_rng >> 7;
  g_rng ^= g_rng << 17;
  return ((double)(g_rng >> 11) + 0.5) / 9007199254740992.0;
}

static double gauss(void) {
  return sqrt(-2.0 * log(uniform())) * cos(2.0 * M_PI * uniform());
}

static float *alloc_rows(int samples) {
  float *buf = (float *)calloc((size_t)ROWS * (size_t)samples, sizeof(float));
  if (!buf) {
    dc_die("oom test buffer");
  }
  return buf;
}

static void add_noise(float *buf, int samples, int from, int to, double rms) {
  for (int r = 0; r < ROWS; r++) {
    for (int t = from; t < to; t++) {
      buf[(size_t)r * (size_t)samples + (size_t)t] += (float)(rms * gauss());
    }
  }
}

/* A different comb per row: harmonics of 44100/1024 Hz from 2 to 16 kHz, random phase. */
static void add_comb(float *buf, int samples, double rms) {
  int first = 47, last = 371;
  double amp = rms * sqrt(2.0 / (double)(last - first + 1));
  double *pattern = (double *)malloc(DC_DECOMB_PERIOD * sizeof(double));
  if (!pattern) {
    dc_die("oom pattern");
  }
  for (int r = 0; r < ROWS; r++) {
    memset(pattern, 0, DC_DECOMB_PERIOD * sizeof(double));
    for (int k = first; k <= last; k++) {
      double phase = 2.0 * M_PI * uniform();
      for (int t = 0; t < DC_DECOMB_PERIOD; t++) {
        pattern[t] += amp * cos(2.0 * M_PI * (double)k * (double)t / DC_DECOMB_PERIOD + phase);
      }
    }
    for (int t = 0; t < samples; t++) {
      buf[(size_t)r * (size_t)samples + (size_t)t] += (float)pattern[t % DC_DECOMB_PERIOD];
    }
  }
  free(pattern);
}

static float *run(const float *in, int samples, mlx_stream s) {
  int shape[3] = {2, ROWS / 2, samples};
  mlx_array x = mlx_array_new_data(in, shape, 3, MLX_FLOAT32);
  mlx_array y = dc_subtract_comb(x, s);
  dc_eval(y);
  if (dc_ndim(y) != 3 || dc_dim(y, 0) != 2 || dc_dim(y, 1) != ROWS / 2 ||
      dc_dim(y, 2) != samples) {
    dc_die("dc_subtract_comb changed the shape");
  }
  float *out = alloc_rows(samples);
  memcpy(out, mlx_array_data_float32(y), (size_t)ROWS * (size_t)samples * sizeof(float));
  mlx_array_free(x);
  mlx_array_free(y);
  return out;
}

/* RMS of a - b over [from, to) of every row, in dB re full scale. */
static double diff_db(const float *a, const float *b, int samples, int from, int to) {
  double sum = 0.0;
  for (int r = 0; r < ROWS; r++) {
    for (int t = from; t < to; t++) {
      size_t i = (size_t)r * (size_t)samples + (size_t)t;
      double d = (double)a[i] - (b ? (double)b[i] : 0.0);
      sum += d * d;
    }
  }
  return 10.0 * log10(fmax(sum / ((double)ROWS * (double)(to - from)), 1e-30));
}

/* A near-silent stem carrying the comb: most of the comb must go. */
static void case_quiet_stem(mlx_stream s) {
  float *clean = alloc_rows(SEGMENT);
  add_noise(clean, SEGMENT, 0, SEGMENT, 1e-6);
  float *in = alloc_rows(SEGMENT);
  memcpy(in, clean, (size_t)ROWS * SEGMENT * sizeof(float));
  add_comb(in, SEGMENT, 1e-5);
  float *out = run(in, SEGMENT, s);
  double before = diff_db(in, clean, SEGMENT, 0, SEGMENT);
  double after = diff_db(out, clean, SEGMENT, 0, SEGMENT);
  printf("test_decomb quiet stem: comb %.1f dBFS -> %.1f dBFS\n", before, after);
  if (before - after < 20.0) {
    dc_die("comb only dropped %.1f dB (want >= 20)", before - after);
  }
  free(clean);
  free(in);
  free(out);
}

/* Audio with nothing frame-locked in it: what is subtracted must be negligible. */
static void case_plain_audio(mlx_stream s) {
  float *in = alloc_rows(SEGMENT);
  add_noise(in, SEGMENT, 0, SEGMENT, 0.1);
  for (int r = 0; r < ROWS; r++) {
    for (int t = 0; t < SEGMENT; t++) {
      in[(size_t)r * SEGMENT + (size_t)t] +=
          (float)(0.2 * sin(2.0 * M_PI * 3001.7 * (double)t / 44100.0));
    }
  }
  float *out = run(in, SEGMENT, s);
  double level = diff_db(in, NULL, SEGMENT, 0, SEGMENT);
  double removed = diff_db(out, in, SEGMENT, 0, SEGMENT);
  printf("test_decomb plain audio: %.1f dBFS in, %.1f dBFS removed\n", level, removed);
  if (level - removed < 50.0) {
    dc_die("removed %.1f dBFS from %.1f dBFS audio with no comb", removed, level);
  }
  free(in);
  free(out);
}

/* Loud first half, silent second half: the silence must stay silent. A plain fold
 * and subtract would put the loud half's average, about -51 dBFS, into it. */
static void case_loud_then_silent(mlx_stream s) {
  int half = SEGMENT / 2;
  float *in = alloc_rows(SEGMENT);
  add_noise(in, SEGMENT, 0, half, 0.1);
  float *out = run(in, SEGMENT, s);
  double leaked = diff_db(out, NULL, SEGMENT, half, SEGMENT);
  printf("test_decomb loud then silent: %.1f dBFS in the silent half\n", leaked);
  if (leaked > -90.0) {
    dc_die("%.1f dBFS leaked into the silent half (limit -90)", leaked);
  }
  free(in);
  free(out);
}

/* Shorter than GROUPS * MIN_PERIODS_PER_GROUP periods: returned as is. */
static void case_too_short(mlx_stream s) {
  int samples = DC_DECOMB_PERIOD * DC_DECOMB_GROUPS * DC_DECOMB_MIN_PERIODS_PER_GROUP - 1;
  float *in = alloc_rows(samples);
  add_noise(in, samples, 0, samples, 1e-6);
  add_comb(in, samples, 1e-5);
  float *out = run(in, samples, s);
  if (memcmp(in, out, (size_t)ROWS * (size_t)samples * sizeof(float)) != 0) {
    dc_die("a segment too short to measure was changed");
  }
  printf("test_decomb too short: unchanged\n");
  free(in);
  free(out);
}

int main(void) {
  mlx_set_error_handler(dc_on_mlx_error, NULL, NULL);
  mlx_stream s = mlx_default_gpu_stream_new();
  case_quiet_stem(s);
  case_plain_audio(s);
  case_loud_then_silent(s);
  case_too_short(s);
  printf("test_decomb ok\n");
  mlx_stream_free(s);
  return 0;
}

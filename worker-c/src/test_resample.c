/* Stepped-tone sweep through dc_wav_resample.
 *
 * Every tone up to 20 kHz must come out within 0.1 dB, and whatever is left after
 * taking that tone out (images, aliases, ripple) must sit 90 dB under it. Tones
 * above the output Nyquist must be removed rather than folded back. */
#include "audio.h"

#include <math.h>

#define PASS_TOL_DB 0.1
#define IMAGE_MAX_DB -90.0
#define PASS_TOP_HZ 20000.0
#define TONE_SECONDS 1.0
#define EDGE_SECONDS 0.1
#define AMPLITUDE 0.5

static DcWav make_tone(int sample_rate, double hz) {
  DcWav wav = {0};
  wav.sample_rate = sample_rate;
  wav.channels = 2;
  wav.frames = (int)(TONE_SECONDS * sample_rate);
  wav.data = (float *)malloc((size_t)wav.channels * (size_t)wav.frames * sizeof(float));
  if (!wav.data) {
    dc_die("oom tone");
  }
  for (int t = 0; t < wav.frames; t++) {
    double phase = 2.0 * M_PI * hz * (double)t / (double)sample_rate;
    wav.data[t] = (float)(AMPLITUDE * sin(phase));
    wav.data[wav.frames + t] = (float)(AMPLITUDE * cos(phase));
  }
  return wav;
}

typedef struct {
  double gain_db;     /* fitted tone against the input amplitude */
  double residual_db; /* what the fit leaves, against the input amplitude */
} ToneFit;

/* Least-squares fit of a sinusoid at `hz` to the middle of one channel. */
static ToneFit fit_tone(const float *y, int frames, int sample_rate, double hz) {
  int skip = (int)(EDGE_SECONDS * sample_rate);
  double ss = 0.0, cc = 0.0, sc = 0.0, ys = 0.0, yc = 0.0;
  for (int t = skip; t < frames - skip; t++) {
    double phase = 2.0 * M_PI * hz * (double)t / (double)sample_rate;
    double sn = sin(phase), cs = cos(phase);
    ss += sn * sn;
    cc += cs * cs;
    sc += sn * cs;
    ys += (double)y[t] * sn;
    yc += (double)y[t] * cs;
  }
  double det = ss * cc - sc * sc;
  double a = (ys * cc - yc * sc) / det;
  double b = (yc * ss - ys * sc) / det;
  double err = 0.0;
  int n = 0;
  for (int t = skip; t < frames - skip; t++) {
    double phase = 2.0 * M_PI * hz * (double)t / (double)sample_rate;
    double d = (double)y[t] - a * sin(phase) - b * cos(phase);
    err += d * d;
    n++;
  }
  double tone_rms = AMPLITUDE / sqrt(2.0);
  ToneFit fit;
  fit.gain_db = 20.0 * log10(fmax(hypot(a, b), 1e-12) / AMPLITUDE);
  fit.residual_db = 20.0 * log10(fmax(sqrt(err / (double)n), 1e-12) / tone_rms);
  return fit;
}

static double rms_db(const float *y, int frames, int sample_rate) {
  int skip = (int)(EDGE_SECONDS * sample_rate);
  double sum = 0.0;
  int n = 0;
  for (int t = skip; t < frames - skip; t++) {
    sum += (double)y[t] * (double)y[t];
    n++;
  }
  return 20.0 * log10(fmax(sqrt(sum / (double)n), 1e-12) / (AMPLITUDE / sqrt(2.0)));
}

static void run_pair(int src_sr, int dst_sr) {
  double worst_gain = 0.0;
  double worst_residual = -300.0;
  double worst_stop = -300.0;
  double out_nyquist = 0.5 * (double)dst_sr;
  double top = fmin(PASS_TOP_HZ, 0.907 * 0.5 * (double)(src_sr < dst_sr ? src_sr : dst_sr));

  /* Passband: 20 Hz to the top in 1/6-octave steps, then the top itself. */
  int steps = (int)floor(log2(top / 20.0) * 6.0) + 1;
  for (int k = 0; k <= steps; k++) {
    double hz = k < steps ? 20.0 * pow(2.0, (double)k / 6.0) : top;
    DcWav wav = make_tone(src_sr, hz);
    int want = (int)(((int64_t)wav.frames * dst_sr) / src_sr);
    dc_wav_resample(&wav, dst_sr);
    if (wav.sample_rate != dst_sr || wav.frames != want || wav.channels != 2) {
      dc_die("%d->%d: got %d frames at %d Hz, want %d", src_sr, dst_sr, wav.frames,
             wav.sample_rate, want);
    }
    for (int c = 0; c < 2; c++) {
      ToneFit fit = fit_tone(wav.data + (size_t)c * (size_t)wav.frames, wav.frames, dst_sr, hz);
      if (fabs(fit.gain_db) > fabs(worst_gain)) {
        worst_gain = fit.gain_db;
      }
      if (fit.residual_db > worst_residual) {
        worst_residual = fit.residual_db;
      }
      if (fabs(fit.gain_db) > PASS_TOL_DB) {
        dc_die("%d->%d: %.1f Hz comes out at %+.3f dB (limit %.1f dB)", src_sr, dst_sr, hz,
               fit.gain_db, PASS_TOL_DB);
      }
      if (fit.residual_db > IMAGE_MAX_DB) {
        dc_die("%d->%d: %.1f Hz leaves %.1f dB of images (limit %.0f dB)", src_sr, dst_sr, hz,
               fit.residual_db, IMAGE_MAX_DB);
      }
    }
    dc_wav_free(&wav);
  }

  /* Stopband: input the output rate cannot hold must not fold back into it. */
  int stop_tones = 0;
  for (double hz = out_nyquist + 50.0; hz < 0.5 * (double)src_sr - 50.0; hz += 187.0) {
    DcWav wav = make_tone(src_sr, hz);
    dc_wav_resample(&wav, dst_sr);
    for (int c = 0; c < 2; c++) {
      double db = rms_db(wav.data + (size_t)c * (size_t)wav.frames, wav.frames, dst_sr);
      if (db > worst_stop) {
        worst_stop = db;
      }
      if (db > IMAGE_MAX_DB) {
        dc_die("%d->%d: %.1f Hz aliases at %.1f dB (limit %.0f dB)", src_sr, dst_sr, hz, db,
               IMAGE_MAX_DB);
      }
    }
    dc_wav_free(&wav);
    stop_tones++;
  }

  printf("test_resample %d->%d passband to %.0f Hz %+.4f dB, images %.1f dB", src_sr, dst_sr,
         top, worst_gain, worst_residual);
  if (stop_tones) {
    printf(", aliases %.1f dB (%d tones)", worst_stop, stop_tones);
  }
  printf("\n");
}

int main(void) {
  run_pair(48000, 44100); /* Rocksmith audio; 147/160 */
  run_pair(96000, 44100);
  run_pair(88200, 44100);
  run_pair(32000, 44100);
  run_pair(22050, 44100);
  run_pair(44100, 48000);
  run_pair(47999, 44100); /* no small ratio: interpolated filter rows */

  /* Same rate is a no-op. */
  DcWav same = make_tone(44100, 1000.0);
  float *before = same.data;
  dc_wav_resample(&same, 44100);
  if (same.data != before || same.frames != 44100) {
    dc_die("44100->44100 should leave the wav untouched");
  }
  dc_wav_free(&same);

  printf("test_resample ok\n");
  return 0;
}

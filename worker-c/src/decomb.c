#include "decomb.h"

#include <math.h>

static mlx_array sum_axis(mlx_array a, int axis, mlx_stream s) {
  mlx_array r = mlx_array_new();
  DC_CHECK(mlx_sum_axis(&r, a, axis, true, s));
  return r;
}

/* |a|^2 of a complex array, as float32. */
static mlx_array power_of(mlx_array a, mlx_stream s) {
  mlx_array mag = dc_abs(a, s);
  mlx_array p = dc_mul(mag, mag, s);
  mlx_array_free(mag);
  return p;
}

/* 0 below DC_DECOMB_MIN_HZ, 1 from there up: the fold cannot tell the comb from
 * sustained notes in the low bins. */
static mlx_array band_mask(mlx_stream s) {
  int bins = DC_DECOMB_PERIOD / 2 + 1;
  int first = (int)ceilf(DC_DECOMB_MIN_HZ * (float)DC_DECOMB_PERIOD / DC_DECOMB_SAMPLE_RATE);
  float mask[DC_DECOMB_PERIOD / 2 + 1];
  for (int k = 0; k < bins; k++) {
    mask[k] = k < first ? 0.0f : 1.0f;
  }
  (void)s;
  return mlx_array_new_data(mask, &bins, 1, MLX_FLOAT32);
}

mlx_array dc_subtract_comb(mlx_array segment, mlx_stream s) {
  int nd = dc_ndim(segment);
  int samples = dc_dim(segment, -1);
  int per_group = samples / DC_DECOMB_PERIOD / DC_DECOMB_GROUPS;
  if (nd < 1 || nd + 2 > DC_MAX_DIM) {
    dc_die("dc_subtract_comb: unsupported rank %d", nd);
  }
  if (per_group < DC_DECOMB_MIN_PERIODS_PER_GROUP) {
    return dc_copy(segment);
  }

  /* Fold each group over its periods: (..., GROUPS, PERIOD). */
  int used_len = DC_DECOMB_GROUPS * per_group * DC_DECOMB_PERIOD;
  mlx_array used = dc_slice_last(segment, 0, used_len, s);
  int shape[DC_MAX_DIM];
  for (int i = 0; i < nd - 1; i++) {
    shape[i] = dc_dim(segment, i);
  }
  shape[nd - 1] = DC_DECOMB_GROUPS;
  shape[nd] = per_group;
  shape[nd + 1] = DC_DECOMB_PERIOD;
  mlx_array grouped = dc_reshape(used, shape, nd + 2, s);
  int fold_axis = nd;
  mlx_array folded = dc_mean_axes(grouped, &fold_axis, 1, false, s);

  mlx_array spectra = mlx_array_new();
  DC_CHECK(mlx_fft_rfft(&spectra, folded, DC_DECOMB_PERIOD, -1, MLX_FFT_NORM_BACKWARD, s));

  /* The comb estimate is the mean over groups; how much the groups disagree gives
   * the variance of that estimate. */
  int group_axis = nd - 1;
  mlx_array total = sum_axis(spectra, group_axis, s);
  mlx_array mean = dc_mul_scalar(total, 1.0f / (float)DC_DECOMB_GROUPS, s);
  mlx_array dev = dc_sub(spectra, mean, s);
  mlx_array dev_power = power_of(dev, s);
  mlx_array scatter = sum_axis(dev_power, group_axis, s);
  mlx_array variance = dc_mul_scalar(
      scatter, 1.0f / (float)(DC_DECOMB_GROUPS - 1) / (float)DC_DECOMB_GROUPS, s);
  mlx_array power = power_of(mean, s);
  mlx_array tiny = mlx_array_new_float(1e-30f);
  mlx_array floor_var = dc_maximum(variance, tiny, s);
  mlx_array snr = dc_div(power, floor_var, s);

  /* Wiener gain 1 - 1/snr on the lines that pass, 0 on the rest. */
  mlx_array one = mlx_array_new_float(1.0f);
  mlx_array zero = mlx_array_new_float(0.0f);
  mlx_array threshold = mlx_array_new_float(DC_DECOMB_MIN_SNR);
  mlx_array snr1 = dc_maximum(snr, one, s);
  mlx_array inv = dc_div(one, snr1, s);
  mlx_array wiener = dc_sub(one, inv, s);
  mlx_array keep = mlx_array_new();
  DC_CHECK(mlx_greater_equal(&keep, snr, threshold, s));
  mlx_array gated = mlx_array_new();
  DC_CHECK(mlx_where(&gated, keep, wiener, zero, s));
  mlx_array mask = band_mask(s);
  mlx_array gain = dc_mul(gated, mask, s);

  mlx_array line_spec = dc_mul(mean, gain, s);
  mlx_array pattern = mlx_array_new();
  DC_CHECK(mlx_fft_irfft(&pattern, line_spec, DC_DECOMB_PERIOD, -1, MLX_FFT_NORM_BACKWARD, s));

  /* (..., 1, PERIOD) -> (..., repeats * PERIOD) -> first `samples`. */
  int repeats = (samples + DC_DECOMB_PERIOD - 1) / DC_DECOMB_PERIOD;
  int reps[DC_MAX_DIM];
  for (int i = 0; i < nd - 1; i++) {
    reps[i] = 1;
  }
  reps[nd - 1] = repeats;
  reps[nd] = 1;
  mlx_array tiled = mlx_array_new();
  DC_CHECK(mlx_tile(&tiled, pattern, reps, (size_t)(nd + 1), s));
  shape[nd - 1] = repeats * DC_DECOMB_PERIOD;
  mlx_array flat = dc_reshape(tiled, shape, nd, s);
  mlx_array comb = dc_slice_last(flat, 0, samples, s);
  mlx_array comb32 = dc_astype(comb, MLX_FLOAT32, s);
  mlx_array out = dc_sub(segment, comb32, s);

  mlx_array_free(used);
  mlx_array_free(grouped);
  mlx_array_free(folded);
  mlx_array_free(spectra);
  mlx_array_free(total);
  mlx_array_free(mean);
  mlx_array_free(dev);
  mlx_array_free(dev_power);
  mlx_array_free(scatter);
  mlx_array_free(variance);
  mlx_array_free(power);
  mlx_array_free(tiny);
  mlx_array_free(floor_var);
  mlx_array_free(snr);
  mlx_array_free(one);
  mlx_array_free(zero);
  mlx_array_free(threshold);
  mlx_array_free(snr1);
  mlx_array_free(inv);
  mlx_array_free(wiener);
  mlx_array_free(keep);
  mlx_array_free(gated);
  mlx_array_free(mask);
  mlx_array_free(gain);
  mlx_array_free(line_spec);
  mlx_array_free(pattern);
  mlx_array_free(tiled);
  mlx_array_free(flat);
  mlx_array_free(comb);
  mlx_array_free(comb32);
  return out;
}

#ifndef DEMUCS_C_DECOMB_H
#define DEMUCS_C_DECOMB_H

#include "util.h"

/* Take the frame-locked comb out of one model segment.
 *
 * htdemucs works on STFT frames 1024 samples apart. Whatever the network adds
 * identically to every frame of a segment comes out as a signal that repeats every
 * 1024 samples: steady tones at multiples of 43.07 Hz, loudest relative to the
 * music in stems that should be near silent. It is fixed for the length of a
 * segment, so it is measured there and subtracted before the overlap-add.
 *
 * The segment is folded over whole 1024-sample periods in DC_DECOMB_GROUPS
 * consecutive pieces. A comb line is subtracted only when it stands
 * DC_DECOMB_MIN_SNR above its own scatter across those pieces; music, which does
 * not repeat at that period, fails the test and is left alone.
 *
 * Same method and constants as demucs-onnx-worker's decomb.py. */
#define DC_DECOMB_PERIOD 1024
#define DC_DECOMB_GROUPS 16
#define DC_DECOMB_MIN_PERIODS_PER_GROUP 4
#define DC_DECOMB_MIN_SNR 16.0f
#define DC_DECOMB_MIN_HZ 2000.0f
#define DC_DECOMB_SAMPLE_RATE 44100.0f

/* `segment` is (..., samples). Returns a new array of the same shape; a segment
 * too short to measure comes back unchanged. */
mlx_array dc_subtract_comb(mlx_array segment, mlx_stream s);

#endif

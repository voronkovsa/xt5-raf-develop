// C interface of the Rust core (src/lib.rs, `mod ffi`). Strings are UTF-8; a failed call writes its reason into
// `err`. A frame is not changed after xt5_open, so one may be used from several threads.
#include <stddef.h>
#include <stdint.h>

typedef struct Xt5Frame Xt5Frame;

uint32_t xt5_film_count(void);
const char *xt5_film_name(uint32_t film);

// NULL on failure. Free with xt5_close.
Xt5Frame *xt5_open(const char *path, char *err, size_t err_len);
void xt5_close(Xt5Frame *frame);

// What the camera recorded about the shot (camera, lens, time, shutter, aperture, ISO, ...): lines of
// "label<TAB>value<LF>" written into text, NUL-terminated, cut at len.
void xt5_info(const Xt5Frame *frame, char *text, size_t len);

// The fast preview: one pixel is step x step blocks of 6 x 6 sensor pixels, upright RGBA.
// temp and tint are -1..1 around the as-shot white balance, ev is in stops.
void xt5_preview_size(const Xt5Frame *frame, uint32_t step, uint32_t *width, uint32_t *height);
void xt5_preview(const Xt5Frame *frame, uint32_t film, float temp, float tint, float ev, uint32_t step, uint8_t *rgba);

// Counts the values of `pixels` RGBA pixels into bins: 256 counts for red, then green, then blue.
void xt5_histogram(const uint8_t *rgba, size_t pixels, uint32_t *bins);

// Size of the upright full-size picture, in pixels.
void xt5_size(const Xt5Frame *frame, uint32_t *width, uint32_t *height);

// The square of the full-size picture whose top-left corner is the pixel (x, y) of the upright picture, moved
// inside the frame if it reaches over an edge: fills rgba (xt5_crop_size squared x 4 bytes). One tile through the
// full pipeline. 0 on success.
uint32_t xt5_crop_size(void);
int32_t xt5_crop(const Xt5Frame *frame, uint32_t film, float temp, float tint, float ev, uint32_t x, uint32_t y,
                 uint8_t *rgba, char *err, size_t err_len);

// Develops at full size and writes path (.png or .jpg). 0 on success.
int32_t xt5_export(const Xt5Frame *frame, uint32_t film, float temp, float tint, float ev, const char *path,
                   char *err, size_t err_len);

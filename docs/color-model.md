# Colour model

Implementation: [cvdpal/color.py](../cvdpal/color.py).
Tests: [tests/test_color.py](../tests/test_color.py).

## sRGB

Colours are 8-bit sRGB triplets as defined by IEC 61966-2-1 [1].

Decoding to linear light uses the exact piecewise transfer function.
For 8-bit input it is a lookup in a 256-entry table, so it costs nothing.

## Linear RGB to XYZ

The matrix is derived from the sRGB primaries (0.64, 0.33), (0.30, 0.60), (0.15, 0.06) and the D65 white point xy = (0.3127, 0.3290).

The commonly printed four- or seven-digit matrices are rounded versions of the same thing.
Deriving it instead has one important property: RGB white maps exactly onto the reference white used for CIELAB.

The relative luminance row is Y = 0.2126390 R + 0.7151687 G + 0.0721923 B (linear components).

## CIELAB

CIELAB is computed relative to the XYZ of RGB white (D65, Y = 1).

Neutral colours (R = G = B) get a* = b* = 0 exactly.
Floating-point rounding would otherwise leave a chroma of about 1e-14.
That looks harmless, but CIEDE2000 contains the term sqrt(C1 × C2), which magnifies it to differences of about 1e-6.
This is enough to flip near-ties: it changed the closest grey of 11 out of 5000 near-boundary colours in a brute-force check before the fix.
The old project had the same artefact.

## CIEDE2000

The formula, defined by the CIE [2, 3], follows Sharma, Wu and Dalal (2005) [4], *The CIEDE2000 Color-Difference Formula: Implementation Notes, Supplementary Test Data, and Mathematical Observations*, including their conventions for zero chroma.
The parametric factors are kL = kC = kH = 1.

All 34 reference pairs of that paper are reproduced to four decimals.

### Precision

Float64 is the reference precision.

Float32 agrees to about 1e-3 on ordinary colour pairs, which is good enough for searching.
It cannot resolve the hue discontinuity at 180° (Sharma pairs 9–15), where a change of 1e-4 in b* changes dE2000 by 0.04.
Results found in float32 are therefore re-evaluated in float64 before ranking.

## GPU

The functions use only the NumPy API and select the array module of their input, so CuPy arrays would run the same code on the GPU.
In practice the GPU is used through OpenCL, with a kernel that follows this implementation; see [opencl.md](opencl.md).

Consumer GPUs are much slower in float64 than in float32 (1/32 of the speed on the GTX 1660 Ti), so GPU work is done in float32.

## References

1. IEC 61966-2-1:1999. *Multimedia systems and equipment – Colour measurement and management – Part 2-1: Colour management – Default RGB colour space – sRGB*.
   Geneva: International Electrotechnical Commission.
2. CIE (2001). *Improvement to industrial colour-difference evaluation* (CIE 142-2001).
   Vienna: Commission Internationale de l’Éclairage.
3. Luo, M. R., Cui, G., & Rigg, B. (2001). The development of the CIE 2000 colour-difference formula: CIEDE2000.
   *Color Research & Application*, 26(5), 340–350.
   <https://doi.org/10.1002/col.1049>
4. Sharma, G., Wu, W., & Dalal, E. N. (2005). The CIEDE2000 color-difference formula: Implementation notes, supplementary test data, and mathematical observations.
   *Color Research & Application*, 30(1), 21–30.
   <https://doi.org/10.1002/col.20070>

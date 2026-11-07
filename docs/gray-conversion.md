# Grey conversion

Implementation: [cvdpal/gray.py](../cvdpal/gray.py).
Tests: [tests/test_gray.py](../tests/test_gray.py).

## Definition

The grey value of an sRGB colour is the 8-bit neutral grey closest to it by CIEDE2000.

This is the model of grayscale vision used throughout the project.
It decides how a colour looks to an achromat, and it decides which isoluminant set a colour belongs to.

## Closed form

When one of the two colours is neutral, CIEDE2000 simplifies a lot.

- The grey has a* = b* = 0, so its chroma C₂ is 0.
- The hue difference term contains sqrt(C₁ × C₂), so it vanishes, and with it the rotation term R_T.
- The chroma difference is −C₁′, and its weight S_C depends on (C₁′ + 0) / 2.
  Neither depends on which grey is chosen.

What remains is

dE00² = (ΔL / S_L)² + K,

where K depends only on the colour, and S_L depends on the mean lightness of the two.

The closest grey therefore depends on the lightness L* of the colour alone.
L* is a function of the relative luminance Y alone.

The 256 greys cut the L* axis into 256 intervals.
The boundary between grey k and grey k + 1 is where both are equally distant, which is found once by bisection.
Converting a colour is then: luminance, lightness, binary search over 255 boundaries.

Converting all 16,777,216 sRGB colours takes about 2 seconds on a laptop CPU.
The old project computed the same thing by brute force in a Python loop that ran for hours, and then repaired it.

## Relation to plain luminance

Rounding the sRGB-encoded luminance, round(255 × encode(Y)), gives the same grey for all but 10,273 colours (0.06 %).
Those differ by one level, because CIEDE2000 puts the boundary between two greys slightly off the midpoint in encoded sRGB.

## Comparison with the old grey Hald CLUT

The old project stored the conversion as a 4096×4096 Hald CLUT, `gray.szieberth.png`.
It was the brute-force result `gray.de2000.png` after a "hole fixing" pass that enforced monotonicity.

Compared over all 16,777,216 colours:

| Old CLUT | Differs from the new conversion | Largest difference |
|---|---|---|
| `gray.szieberth.png` | 176,861 colours (1.05 %) | 1 level |
| `gray.de2000.png` | 176,308 colours (1.05 %) | 1 level |

The differing colours all lie within 0.18 L* (median 0.004 L*) of an interval boundary.
In 95 % of them the old CLUT is one level darker.
This points to slightly different constants in the 2021 version of the `colour-science` library, plus the neutral-chroma artefact described in [color-model.md](color-model.md).
The exact cause was not pinned down.

The new conversion is checked against a brute-force CIEDE2000 search, both on random colours and on the 5,000 colours closest to a boundary.
It is also monotone in each channel by construction, so no repair pass is needed.

## Hald CLUT export

External tools can use the conversion as a Hald CLUT:

```bash
python -m cvdpal.gray gray.png
```

## Caveat: what "achromatopsia" means here

This model is grayscale by photopic luminance.
It is the right model for grayscale printing, grayscale displays and photocopies.

Complete achromatopsia (rod monochromacy) sees with the rods instead, whose sensitivity peaks near 507 nm.
To a rod monochromat, blue-greens look lighter and reds darker than this model predicts.
Blue cone monochromacy differs again.

The palettes are therefore optimised for grayscale vision as defined above.
A scotopic model may be evaluated later.

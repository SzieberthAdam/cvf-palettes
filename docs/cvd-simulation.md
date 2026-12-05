# Colour vision deficiency simulation

Implementation: [cvdpal/cvd.py](../cvdpal/cvd.py).
Tests: [tests/test_cvd.py](../tests/test_cvd.py).

## Decision

- Protanopia and deuteranopia use the model of Machado, Oliveira and Fernandes (2009) [1].
- Tritanopia uses the model of Brettel, Viénot and Mollon (1997) [2], because the Machado model does not cover it.
- Colour differences are computed from the unclipped simulated colour, without rounding to 8 bits.
- Only the CLUT export clips and rounds, because it produces colours for a screen.

The review behind this decision is below.
`model=` and `clip=` select the other variants.

## Machado, Oliveira and Fernandes (2009)

The main model is that of Machado, Oliveira and Fernandes, *A Physiologically-based Model for Simulation of Color Vision Deficiency*, IEEE TVCG 15(6), 2009, pp. 1291–1298.
A correction of two equations appeared in IEEE TVCG 16(2), 2010, p. 352; it does not change any published matrix.
The old project named its files `machado2010` after that correction; the model itself is from 2009.

The model is a two-stage one.
Cone responses (Smith and Pokorny [3]) are combined into opponent channels (Ingling and Tsou [4]), and a deficiency is a change of one cone's spectral sensitivity.
Projecting the display primaries onto the opponent channels gives one 3×3 matrix per condition, which acts on linear RGB (Eq. 24 of the paper).

The matrices used are the severity 1.0 entries published by the authors, as reproduced by colour-science.
They are applied to linear sRGB, which is correct: the matrix comes from projecting light spectra, so it is linear in light.

Achromatopsia is not part of this model; it is the grey conversion of [gray-conversion.md](gray-conversion.md).

## Grey axis

The model keeps greys unchanged by construction (Eq. 9 of the paper).
The published six-digit matrices miss this by up to 1e-6 per row, which would leave a spurious chroma on greys (see [color-model.md](color-model.md)).
Greys are therefore passed through unchanged.

## Agreement with the old project

`simulate_srgb8(..., model="machado")` reproduces the old `deuta`, `prota` and `trita.machado2010.png` Hald CLUTs bit for bit, for all 16.7 million colours.
One CLUT takes about 4 seconds to compute.

The palette search uses `simulate_lab` instead.
It goes from the simulated linear RGB straight to CIELAB, without rounding to 8 bits.
The old project rounded, which moved the simulated colour by a median of 0.14 and at most about 1.1 dE2000.

## Brettel, Viénot and Mollon (1997)

The alternative dichromat model is Brettel, Viénot and Mollon, *Computerized simulation of color appearance for dichromats*, J. Opt. Soc. Am. A 14(10), 1997.
`model="brettel"` selects it.

A dichromat sees a colour as the point, on one of two half-planes in LMS space, that has the same responses from the two remaining cones.
Both half-planes contain the neutral axis.
The second vector of each is a spectral colour that unilateral dichromats see alike with both eyes: 475 and 575 nm for protanopia and deuteranopia, 485 and 660 nm for tritanopia.

The implementation follows common practice for sRGB displays:

- cone fundamentals of Smith and Pokorny (1975) [3] from Judd-Vos XYZ [5], the same ones that Machado et al. use;
- the anchor wavelengths from the Judd-Vos colour matching functions (CVRL [6]);
- sRGB white (D65) as the neutral axis, so that greys stay grey;
- the half-plane chosen by the side of the plane spanned by the neutral axis and the missing cone axis.

Each half-plane is a fixed 3×3 matrix on linear RGB, so the cost is the same as Machado's.

The tests check that greys and both anchors stay fixed, that each matrix is a rank-2 projection, and that the two halves meet without a jump.

For protanopia and deuteranopia, Brettel and Machado differ by a median of 2.2 and 1.8 dE2000 (95th percentile 6.1 and 4.6).
This agrees with the paper's claim that the two are equivalent for dichromacy.

## Review

The review of the Machado model against its paper raised two questions, which led to the decision above.

### Tritanopia is outside the Machado model

The paper states that the model is not intended for tritanopia, because there is no genetic basis for a replacement model of the S cones.
It only approximates tritanomaly by shifting the S-cone sensitivity.

The "tritanopia" matrix in use is that 20 nm tritanomaly matrix.
It is not a dichromat simulation: the protanopia and deuteranopia matrices have rank 2 (colour space collapses onto a plane, as it should for a dichromat), while the tritan matrix keeps full rank, with a smallest singular value of 0.156.

For tritanopia, Brettel and Machado differ by a median of 7.6 dE2000 (95th percentile 18.6, maximum 21.5).

### Clipping

Many simulated colours fall outside the sRGB gamut and are clipped to [0, 1] in linear RGB:

| Condition | Outside the gamut, Machado | Outside the gamut, Brettel | dE2000 moved by clipping (Machado), median | 95th percentile | Maximum |
|---|---|---|---|---|---|
| Protanopia | 27.4 % | 27.1 % | 2.2 | 11.0 | 13.8 |
| Deuteranopia | 14.0 % | 16.7 % | 5.3 | 13.2 | 15.4 |
| Tritanopia | 36.6 % | 15.4 % | 2.9 | 12.4 | 19.6 |

The dE2000 statistics are over the clipped colours in a sample of random colours.

Clipping is needed to show a simulated colour on a screen, but it is not part of either model.
For measuring colour differences the unclipped colour is the model's actual prediction, and CIELAB is defined for it.
`clip=False` gives the unclipped variant.

### Effect on the published CVF palettes

The smallest dE2000 in each CVD view of the first published palette (CVF03–CVF08), and the rank it gets among the published palettes of the same size when ranked by the sorted minima of the three CVD views:

| Palette | Old: Machado, clipped, 8-bit | Machado, clipped | Machado, unclipped | Brettel tritan, clipped | Brettel tritan, unclipped |
|---|---|---|---|---|---|
| CVF03 | 43.3 / 45.3 / 43.3 — 1st | 43.3 / 45.2 / 43.2 — 1st | 43.3 / 43.8 / 43.2 — 1st | 43.3 / 45.2 / 42.9 — 1st | 43.3 / 43.8 / 42.9 — 1st |
| CVF04 | 35.6 / 38.9 / 35.6 — 1st | 35.6 / 38.9 / 35.6 — 1st | 35.6 / 39.8 / 35.6 — 1st | 35.6 / 38.9 / 34.5 — 2nd | 35.6 / 39.8 / 34.5 — 2nd |
| CVF05 | 30.7 / 31.4 / 30.8 — 1st | 30.5 / 30.7 / 30.7 — 1st | 30.5 / 33.3 / 30.8 — 1st | 30.5 / 30.7 / 25.7 — 5th | 30.5 / 33.3 / 25.7 — 5th |
| CVF06 | 30.9 / 30.6 / 27.2 — 1st | 30.8 / 30.2 / 27.1 — 7th | 30.8 / 30.5 / 28.9 — 5th | 30.8 / 30.2 / 24.5 — 6th | 30.8 / 30.5 / 26.9 — 6th |
| CVF07 | 24.7 / 25.8 / 24.6 — 1st | 24.7 / 25.9 / 24.5 — 1st | 24.7 / 25.4 / 24.5 — 8th | 24.7 / 25.9 / 20.3 — 13th | 24.7 / 25.4 / 20.3 — 13th |
| CVF08 | 23.1 / 24.5 / 23.4 — 1st | 23.1 / 24.5 / 23.3 — 1st | 23.1 / 24.1 / 23.3 — 4th | 23.1 / 24.5 / 19.4 — 10th | 23.1 / 24.1 / 19.4 — 11th |

Values are deuteranopia / protanopia / tritanopia.
The Brettel columns use Machado for protanopia and deuteranopia.

Three things follow:

- Even the 8-bit rounding of the old pipeline was enough to change the best CVF06 palette.
- Clipping changes the ranking from 6 colours upwards.
- With Brettel's tritanopia, the tritan view becomes the weakest CVD view from 5 colours upwards, about 4–5 dE2000 lower than Machado predicts, and the published palettes are no longer the best of their sets.

## Export

`python -m cvdpal.cvd OUTDIR` writes `protanopia.machado2009.png`, `deuteranopia.machado2009.png` and `tritanopia.brettel1997.png` Hald CLUTs for external tools.
`--model machado` or `--model brettel` uses one model for all three.

## References

1. Machado, G. M., Oliveira, M. M., & Fernandes, L. A. F. (2009). A physiologically-based model for simulation of color vision deficiency.
   *IEEE Transactions on Visualization and Computer Graphics*, 15(6), 1291–1298.
   <https://doi.org/10.1109/TVCG.2009.113>
2. Brettel, H., Viénot, F., & Mollon, J. D. (1997). Computerized simulation of color appearance for dichromats.
   *Journal of the Optical Society of America A*, 14(10), 2647–2655.
   <https://doi.org/10.1364/JOSAA.14.002647>
3. Smith, V. C., & Pokorny, J. (1975). Spectral sensitivity of the foveal cone photopigments between 400 and 500 nm.
   *Vision Research*, 15(2), 161–171.
   <https://doi.org/10.1016/0042-6989(75)90203-5>
4. Ingling, C. R., Jr., & Tsou, B. H.-P. (1977). Orthogonal combination of the three visual channels.
   *Vision Research*, 17(9), 1075–1082.
   <https://doi.org/10.1016/0042-6989(77)90013-X>
5. Vos, J. J. (1978). Colorimetric and photometric properties of a 2° fundamental observer.
   *Color Research & Application*, 3(3), 125–128.
   <https://doi.org/10.1002/col.5080030309>
6. Colour & Vision Research Laboratory. *CVRL database* of colour matching functions and cone fundamentals.
   University College London.
   <http://www.cvrl.org/>

# The method in plain words

This page explains how the CVF palettes are made, without formulas or code.
The exact method, with every detail and measurement, is in the other pages of [docs/](.); the main one is [cvf.md](cvf.md).

## The goal

A chart, a map or a diagram often needs a few colours that must never be mixed up.
Most palettes are chosen for people with normal colour vision.
About one man in twelve (8 %) and one woman in two hundred see colours differently, and for them two of those colours may look the same.

A CVF palette ("colour vision friendly") is a set of N colours, from 2 to 16, chosen so that every two of them stay as different as possible for everybody:

- normal colour vision;
- protanopia and deuteranopia, the two kinds of red–green colour blindness;
- tritanopia, the rare blue–yellow colour blindness;
- achromatopsia, seeing no colour at all, only shades of grey.

The same palette also holds up when it is printed in black and white, because that is what achromatopsia sees.

## Measuring "different"

To choose colours, the difference between two colours has to be a number.
The project uses CIEDE2000 (written dE2000 or dE), the standard formula of the colour industry for how different two colours look to a human eye.

Rough guide to the numbers:

- about 1: the smallest difference a trained eye can just see side by side;
- about 5: clearly different when side by side;
- 10 and more: different at a glance;
- 30 and more: different even when they are far apart on the page.

The numbers are computed in the CIELAB colour space, which is built to follow human perception, from the standard sRGB colours of a computer screen.

## Seeing with other eyes

How does a colour look to someone with protanopia?
Vision scientists have published models that answer this: given a colour, they give the colour that a person with the deficiency sees.
The project uses the model of Machado, Oliveira and Fernandes (2009) for protanopia and deuteranopia, and that of Brettel, Viénot and Mollon (1997) for tritanopia.
The models are taken at full strength, the most severe form of each deficiency; the milder forms see more colour difference, not less.

Achromatopsia is the simplest case: every colour becomes the grey that looks closest to it.

So every colour of a palette exists in five versions, one per kind of vision, and every pair of colours has five differences.

## The score of a palette

A palette is only as good as its weakest pair.
If two colours of a twelve-colour palette look alike to a deuteranope, the other sixty-five pairs do not help.

So the score of a palette is its smallest difference: over all pairs of colours, in normal vision, protanopia, deuteranopia and tritanopia.
The search makes this smallest difference as large as possible.

When two palettes have the same smallest difference, the one whose second smallest difference is larger wins, and so on down the list.

For example, the best palette of five colours, CVF05.01, scores 31.108307.
Whichever two of its colours you take, and whichever of the four kinds of vision you look with, they differ by at least 31 dE.

## Grey first

Achromatopsia is the hardest case by far.
Without colour, the only thing left to tell colours apart is how light or dark they are, and there are only so many steps between black and white.

So the work starts with the greys.
The first job is to find the N shades of grey, black and white included, whose smallest difference is as large as possible.
These are the GRAYSCALE palettes, and they can be found exactly, in a fraction of a second ([grayscale-palettes.md](grayscale-palettes.md)).
For five colours the best greys are 00, 43, 77, AF and FF in hex, at least 18.5 dE apart; for sixteen colours only 4.8 dE.

Then every colour of a CVF palette must have exactly one of these greys.
The first colour is pure black and the last is pure white.
Each colour in between is chosen from the screen colours that turn into its grey: from about 9,000 to 124,000 colours per grey, of every hue, from deep blues to bright oranges.

This decides the order of the work.
Grey vision gets the best that is possible, and it is fixed before any colour is chosen.
Then, within those greys, the colours are chosen for the other four kinds of vision, which have far more room.

## Why it is hard

Choosing one colour for each grey sounds simple, but the numbers explode.
For five colours there are three greys to fill, with about 60,000, 116,000 and 88,000 candidates: 610 million million palettes.
For sixteen colours the count has 68 digits.
Even at billions of palettes a second, checking them all would take longer than the age of the universe.

So two kinds of search are used: a fast one that finds very good palettes, and a slow one that proves which palette is the best.

## The fast search: climbing hills

Imagine a landscape where every point is a palette and the height is its score.
The search drops climbers at random points and lets each of them walk uphill until no step leads higher.

- **One step** replaces one colour with the best colour of the same grey.
  The graphics card checks every candidate colour of a grey against the rest of the palette, for 256 climbers at once.
- **A double step** replaces two colours at once, when no single change helps.
  It finds the way up when two colours block each other.
- **A close look** checks, around the best palettes, many combinations of nearby colours in all the greys at once.

A climber stops on a hilltop, a palette that no small change improves.
The landscape has many hilltops, so the search restarts again and again: half of the climbers start at random, half near the best palettes found so far.
Every hilltop found is saved, and the next run carries on from them.

This search cannot prove that a better palette does not exist somewhere else.
It only finds better and better ones, and on the larger sizes it keeps improving with more time.

## The slow search: checking everything

For the smaller sizes, every palette can be checked, with a trick that skips almost all of them without looking.

Once a good palette is known, say with a score of 31, any colour that is closer than that to black, to white or to an already chosen colour can be crossed out.
Each colour chosen crosses out many colours of the other greys, and soon few are left.
A palette that would beat the threshold is never crossed out, so nothing better can be missed.

This exhaustive search ("bruteforce" in the files) proves the best palette of a size:

| Size | Palettes | Result |
|---|---|---|
| CVF03 | 116,137 | every one evaluated directly |
| CVF04 | 8.5·10⁹ | proven in about a minute |
| CVF05 | 6.1·10¹⁴ | proven in 46 minutes |
| CVF06 | 4.0·10¹⁹ | proven |

From CVF07 on, the fast search is the only practical one, and the best palettes there are the best found so far, not proven best.

## Twelve to choose from

The best palette is not always the one you want: its blue may clash with your brand, or you may need a red.
So each size offers up to twelve palettes.

They are taken from the good palettes found, those that score at least 90 % of the best.
Among these, the twelve are chosen to be as different from each other as possible: first the best one, then each time the palette farthest from all those already chosen.
So the twelve cover the whole range of good choices, instead of twelve near copies of the winner.
They are named CVFNN.01 to CVFNN.12, best first.

## What the numbers do not tell

- **They are models.**
  The simulations describe typical eyes.
  Real people vary, and a mild deficiency sees more than the model.
- **They assume a standard screen.**
  The colours are exact sRGB values; an uncalibrated screen, a projector or a printer shifts them.
- **Small differences are small for everyone.**
  Sixteen colours cannot all be far apart: the best sixteen-colour palette keeps every pair only about 16.7 dE apart in colour vision, and its neighbouring greys only 4.8 dE apart.
  Use as few colours as the chart needs.
- **Order matters for grey.**
  The colours of a palette go from black to white.
  In grey vision each colour is a different step, so colours that are next to each other in the palette are the hardest pair for an achromat.

## Where to go next

- [cvf.md](cvf.md): the search in full, with the measurements.
- [grayscale-palettes.md](grayscale-palettes.md): the grey levels.
- [cvd-simulation.md](cvd-simulation.md): the simulation models and why they were chosen.
- [color-model.md](color-model.md): the colour space and the CIEDE2000 formula.
- [bruteforce.md](bruteforce.md): the exhaustive search as a general tool.

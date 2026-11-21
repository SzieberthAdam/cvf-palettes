"""cvdpal: colour palettes that stay distinguishable for every colour vision.

Modules:

* ``color``: sRGB, CIELAB and CIEDE2000 math (NumPy API, GPU-ready).
* ``gray``: closed-form colour to grey conversion.
* ``grayscale``: exact GRAYSCALE palette generator.
* ``cvd``: colour vision deficiency simulation (Machado, Brettel) and vision types.
* ``bruteforce``: exhaustive max-min palette search for chosen visions.
* ``opencl``: CIEDE2000 on the GPU through OpenCL, called with ctypes.
* ``io``: JASC-PAL, HEX and PNG palette files.
* ``haldclut``: Hald CLUT export and import for external tools.
"""

__version__ = "0.1.0"

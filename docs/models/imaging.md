# Imaging

Code: `radarsim/signal/sar_isar.py`, `radarsim/simulation/imaging.py`.

**Tools → Imaging (SAR / ISAR)** (Ctrl+I) makes an image from the scene as it is at that moment: an
ISAR image of the selected object, or a stripmap SAR image of a patch of
ground. The computation runs beside the simulation on a copy of the radar and
the targets.

A search radar's megahertz or two of bandwidth resolves 100 m, which is no
image. Both modes therefore take an imaging bandwidth of their own, as a radar
switched to a wideband mode would, and keep the rest from the scenario:
frequency, PRF, antenna, the motion of the target and the strength of its echo.

In both, range is resolved by the bandwidth,

\[
\delta_r = \frac{c}{2B},
\]

1 m at 150 MHz. The two differ in where the cross-range resolution comes from.

## ISAR

A body that turns by a small angle \(\Delta\theta\) in front of the radar gives
each of its scatterers a Doppler shift proportional to its cross-range offset
\(y\): \(f_d = 2\Omega y/\lambda\) at turn rate \(\Omega\). A Fourier transform
over the coherent interval \(T\) separates them with the resolution

\[
\delta_{cr} = \frac{\lambda}{2\,\Omega T} = \frac{\lambda}{2\,\Delta\theta} .
\]

The turn that counts is the turn of the target relative to the line of sight:
its own turn rate less the rate at which the line of sight rotates,
\(v_\perp / R\). A target flying past at 250 m/s and 50 km turns at 0.3°/s; at
X band a 1 m cross-range resolution then needs about 3 s. A target flying
straight at the radar does not turn, and the window says so instead of drawing
a line.

Without a given interval, \(T\) is chosen so that \(\delta_{cr} = \delta_r\),
between 0.2 s and 8 s. The Doppler spread of the target is a small part of the
PRF, so the pulses are added in groups before the transform.

**The target** is a set of point scatterers laid out along a fuselage, wings
and tail (a hull with superstructure for a ship, a body with fins for a
missile) of a size typical of its type. Their powers add up to the target's
cross-section; nose, wing roots and tail get more weight. The layout is a
drawing, not an electromagnetic model: it shows what resolution does to a
target of that size, and it is no prediction of what the image of any real
aircraft looks like.

**The noise** is the thermal noise of the last look at the target, per pulse.

The image axes are range and cross-range in metres. The cross-range scale
depends on the turn rate, which the simulator knows and a real radar has to
estimate.

## SAR

A radar that flies past a scene at speed \(V\) sees each point of the ground
with a range history

\[
R(t) = \sqrt{R_0^2 + V^2 t^2} \approx R_0 + \frac{V^2 t^2}{2 R_0},
\]

a chirp in slow time. Compressing it gives the along-track resolution
\(L/2\) for an antenna of length \(L\), whatever the range and the wavelength.
The antenna length is taken from the radar's azimuth beamwidth,
\(L = 0.886\,\lambda/\theta_{az}\).

The raw echoes of the point scatterers are generated pulse by pulse with the
two-way pattern of the antenna, and focused by the range-Doppler algorithm
(Cumming & Wong 2005):

1. range compression with the transmitted chirp;
2. transform along the track. At Doppler frequency \(f\) a scatterer whose
   closest range is \(R_0\) appears at \(R_0 / D(f)\), with
   \(D(f) = \sqrt{1 - (\lambda f / 2V)^2}\);
3. secondary range compression, which removes the range broadening that the
   coupling of range and azimuth leaves at the edges of the Doppler band;
4. range cell migration correction: each range gate is read back from
   \(R_0/D\) with an 8-point windowed sinc;
5. azimuth compression with the phase \(4\pi R_0 D(f)/\lambda\) of each gate,
   optionally with Hamming weighting, and the transform back.

The exact hyperbolic phase is used, not its parabolic approximation.

**The scene** is a set of reference reflectors of 100 m² around its centre,
some of them in pairs 2.5 resolution cells apart in each axis, which show the
resolution, and whatever objects of the scenario lie in the patch. A target
that moves is displaced along the track by \(R\,v_r/V\) and smeared, because
the processor takes its Doppler shift for a position: a vehicle driving at
5 m/s across a track flown at 100 m/s from 10 km appears 500 m from where it
is.

**The platform.** A radar that moves in the scenario is its own platform. For
a radar that stands, the window asks for a speed and a height, and the image is
the one an aircraft carrying this radar would make flying past. The noise is
thermal, from the radar equation in free space with the energy of the radar's
pulse.

The tests focus single points and check the widths of the response against
\(c/2B\) and \(L/2\), the position of the peak, and the displacement of a
moving point.

## Limits

- Broadside stripmap on a straight track at constant speed. No squint, no
  spotlight, no motion errors and no autofocus.
- The ground itself is not imaged. There is no distributed clutter, speckle,
  shadow or layover: reflectors on a dark background.
- Secondary range compression uses the range of the scene centre for the whole
  swath, which is adequate for the narrow swaths offered here.
- ISAR assumes the target's translation removed. Only the envelopes are
  re-aligned; there is no phase autofocus, and a target that changes its turn
  rate within the interval would be blurred in reality and is not here.
- Scatterers are points with fixed amplitudes. No shadowing between them, no
  aspect dependence and no moving parts.

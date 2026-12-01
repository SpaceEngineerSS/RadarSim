# The interface

![Main window](assets/screens/ppi_naval.png)

The window has five parts:

- **Header**: the scenario, the mode (`LIVE`, `PAUSED`, `REPLAY`, `EDIT`) and,
  when the scenario has several radars, which one the displays show.
- **Objects and tracks** (left): every object of the scene with its range, or
  `masked` / `jammed`, and below it the table of the radar's tracks. Chaff and
  decoys appear when they are released.
- **Scopes** (centre): six views of the same picture, switched with the tabs
  or the keys 1 to 6.
- **Inspector and settings** (right): the selected object or track, then the
  radar, processing, environment and electronic-attack settings.
- **Drawer and transport** (bottom): the event log and the analysis tabs, above
  the controls for play, step, restart and speed, the simulated time with the
  progress through the scenario, and the record button.

## Scopes

### PPI

Plan position, North up, centred on the radar.

What the radar holds:

- **Plots** are small dots where a look gave a detection. They fade over one
  scan. A plot made by noise or clutter looks like any other; with ground truth
  on it is drawn in another colour.
- **Tracks** are squares: hollow while tentative, filled when confirmed, amber
  while coasting. A line from the symbol shows where the track will be after
  the time printed at the bottom of the scope, and an ellipse its 2σ position
  uncertainty (**View → Show track uncertainty**).
- **Strobes**: the bearing of a noise jammer, as a red wedge.
- A repeater's **false echo** has a symbol of its own.

Ground truth uses the usual affiliation shapes (circle friend, diamond hostile,
square neutral, quatrefoil unknown, × for chaff and decoys) and can be hidden
with `T`, which leaves what a radar operator would see. **View → Symbols…**
shows the whole legend.

Labels are placed so that they cover neither each other nor a symbol, with a
thin line to their object when they had to move away. A track's number is
shown for the selected track and the one under the cursor.

Moving about:

- the wheel zooms about the cursor and a drag moves the picture; `F` fits all
  objects;
- `+` and `−` step the range scale, the outer ring;
- the cursor's range and bearing from the radar are printed at the bottom;
- a click selects an object or a track, a click on nothing clears the
  selection.

**Measure** (`M`): click two points for the distance and bearing from the first
to the second. A line that starts on an object follows it and also gives the
time the object would need to cover the distance at its present speed. A
right-click clears the line, Esc leaves the tool.

In a network the PPI also draws the other sites, their strobes, the tracks
held by more than one radar and the jammers located by crossed bearings, with
their error ellipses.

![A stand-off jammer located by two sites](assets/screens/network.png)

### B-scope

Azimuth against range, the display of a sector-scanning fighter radar. Plots,
tracks, strobes and ground truth as on the PPI; objects and tracks are selected
the same way.

![B-scope during the close air combat scenario](assets/screens/bscope.png)

### RHI

Height against ground range along one bearing, with the terrain profile, the
horizontal through the antenna and the elevation beam. It follows the selected
object, otherwise the antenna. Heights are relative to the radar's tangent
plane, so the Earth curves away below the horizontal and a low target far out
is seen to be below it. Tracks with a height estimate are drawn at that height.

![RHI along the bearing of a low flyer hidden by a ridge](assets/screens/rhi.png)

### A-scope

Power against range along the beam, in dB above the mean thermal noise: one
pulse after the matched filter, with receiver noise, noise jamming, surface
clutter and the echoes of whatever is in the beam. The dashed line is the
detection threshold of one pulse for the set false-alarm probability; with a
CFAR it is the adaptive threshold computed over this very profile, so it rises
where the clutter is. The trace comes from the engine
(`radarsim.simulation.ascope`), not from the display.

![A-scope with the GO-CFAR threshold](assets/screens/ascope.png)

### Range–Doppler

The output of the coherent pulse-Doppler processor: matched filter, canceller,
windowed Doppler transform. It is off by default because it is the most
expensive part of a step; switch it on from the view or in the settings. Dashed
lines mark the blind speeds. A target faster than the unambiguous velocity
shows folded, at the wrong Doppler, which is what a radar would see.

### 3D

The scene around the radar in OpenGL: terrain, the beam axis, the objects with
a line down to the ground and the tracks at their estimated height. Heights are
drawn five times larger than distances. A click selects the nearest object. The
view loads when its tab is first opened; a machine without OpenGL shows a note
there and runs everything else.

## Tracks

The track table lists number, range, bearing, speed and status. Selecting a
row selects the track on the scopes, and the inspector then shows its position
and velocity with their uncertainties, hits and misses, quality, the height
estimate where the radar measures elevation, and with the IMM the probability
that the target is turning. See [Tracking](models/tracking.md).

## Settings

Every field writes straight to the running simulation, and the panel is read
back from the simulation when a scenario loads, so what is shown is what is
simulated. Hover a label for a short explanation. A value the simulation cannot
use is refused with a message and the field goes back: a surface model outside
its range of validity, for one. In a network the panel belongs to the radar on
display.

The mouse wheel changes a field only when the field has the focus, so that
scrolling the panel does not change the radar.

## Drawer

- **Events**: first detections, tracks started, confirmed and lost, masking by
  terrain, range ambiguity, jamming and burn-through, a jammer located, and
  notes on models that were left out of a look because the scenario is outside
  their range. The list can be filtered.
- **Coverage**: Pd and SNR of one dwell against range for a probe target, with
  the physics of the present run. The 50 % and 90 % ranges are printed beside
  the plot.
- **Monte Carlo**: repeats independent looks at a set of ranges and plots the
  share that detected, with 95 % Wilson intervals, against the theoretical
  curve.
- **Tracking accuracy**: runs the scenario from the start a number of times
  with different seeds and plots the OSPA distance between targets and
  established tracks: the mean and the band from the 10th to the 90th
  percentile. The scenario on display is not disturbed.

![Coverage of the basic tracking radar](assets/screens/coverage.png)

**File → Export report…** writes the events with a summary per object, and
**File → Save scope image…** the scope as PNG or SVG. See
[Output files](formats.md).

## Scenario editor

**Tools → Scenario editor** (Ctrl+Shift+E) pauses the run and goes back to its
start, which is what the editor changes.

- **Place object** puts a new aircraft where you click on the PPI, heading for
  the radar.
- Drag an object to move it. Drag the end of its velocity line to set course
  and speed.
- With an object selected, **Add waypoints** in the inspector lets you click a
  route on the PPI. The object flies to the waypoints in turn at its speed and
  straight on after the last; **Clear route** removes them.
- The inspector edits name, affiliation, type, RCS, fluctuation, altitude,
  speed, heading and turn rate.
- `Del` removes the selected object. Ctrl+Z and Ctrl+Y undo and redo every
  change made in the editor.

**File → Save scenario as…** writes the result in the
[scenario format](scenario-format.md); **File → New scenario** starts from an
empty scene. A scenario with unsaved changes asks before it is replaced or the
window closed, and restarting an unsaved scenario restarts what is on the
screen, not the file.

![Editing a scenario](assets/screens/editor.png)

## Imaging

**Tools → Imaging (SAR / ISAR)…** (Ctrl+I) opens a window that makes an ISAR
image of the selected object or a SAR image of the ground around it. The image
is computed beside the simulation, which keeps running. See
[Imaging](models/imaging.md) for what the picture is and is not.

## Recording and replay

The record button (Ctrl+R) writes what the displays show to an HDF5 file; the
transport bar shows `REC` and the recorded time. **File → Open recording…**
plays a file back on the same displays, with the progress bar as a time line to
drag and the speed buttons as in a live run. Leaving the replay returns to the
scenario where it was.

## Appearance and performance

**View → Theme** offers a dark and a light theme, **View → Language** English
and Turkish; both apply after a restart. The window remembers its layout, the
scenario, the open tab, the range scale, the speed and the folders last used.

The simulation advances in fixed steps on its own thread, whatever the screen
does. The display aims for 60 frames a second, extrapolates motion between
simulation steps, draws only the visible scope and drops to 30 or 20 frames a
second by itself when frames take too long. **View → Performance → Light**
fixes 30 frames a second and turns off antialiasing and the afterglow of the
sweep. **View → Reduce motion** turns off the interface's animations.
**View → Frame statistics** shows the frame rate and the time a step takes.

## Keyboard

| Key | Action |
|---|---|
| Space | play / pause |
| . | single step while paused |
| R | restart the scenario |
| 1 … 6 | PPI, B-scope, RHI, A-scope, range–Doppler, 3D |
| + / − | range scale |
| wheel, drag | zoom about the cursor, move the picture |
| F | fit all objects |
| M | measure |
| T | ground truth on/off |
| Esc | leave a mode, then clear the selection |
| Ctrl+O / Ctrl+S | open / save scenario |
| Ctrl+E | export report |
| Ctrl+Shift+S | save scope image |
| Ctrl+I | imaging |
| Ctrl+R | record |
| Ctrl+Shift+E | scenario editor |
| Ctrl+Z / Ctrl+Y | undo / redo in the editor |
| Del | delete the selected object in the editor |
| Ctrl+J | show or hide the drawer |
| F1 | this list |
| F11 | full screen |

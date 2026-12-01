# Tracking

Code: `radarsim/tracking/measurement.py`, `tracker.py`, `kalman.py`, `ekf.py`,
`imm.py`, `monopulse.py`.

Every plot of a look goes to a track-while-scan tracker: echoes of targets,
false echoes of repeaters, noise and clutter alarms alike. The tracker never
learns what made a plot.

## Plots

A plot is the measured range and azimuth, their standard deviations
([Detection](detection.md#measurements)) and, where the radar measures
elevation, a height. The tracker works in East and North. The conversion is the
unbiased one of Mo, Song, Zhou, Sun & Bar-Shalom (1998): with
\(\lambda = e^{-\sigma_\theta^2/2}\),

\[
x = x_s + \frac{\rho\sin\theta}{\lambda}, \qquad y = y_s + \frac{\rho\cos\theta}{\lambda},
\]

because the plain conversion falls short of the target on average, and the
covariance is that of the error given the measured values, with
\(\lambda' = e^{-2\sigma_\theta^2}\):

\[
\begin{aligned}
R_{xx} &= (\lambda^{-2} - 2)\rho^2\sin^2\theta + \tfrac12(\rho^2 + \sigma_\rho^2)(1 - \lambda'\cos 2\theta),\\
R_{yy} &= (\lambda^{-2} - 2)\rho^2\cos^2\theta + \tfrac12(\rho^2 + \sigma_\rho^2)(1 + \lambda'\cos 2\theta),\\
R_{xy} &= (\lambda^{-2} - 2)\rho^2\sin\theta\cos\theta + \tfrac12(\rho^2 + \sigma_\rho^2)\,\lambda'\sin 2\theta .
\end{aligned}
\]

For small angle errors this is the ellipse of \(\sigma_\rho\) along the line of
sight and \(\rho\,\sigma_\theta\) across it: at 100 km a plot good to 30 m in
range and 0.2° in azimuth is 350 m wide. A tracker that takes one number for
both is wrong by an order of magnitude one way or the other.

A radar with stacked beams or a pencil beam measures elevation, and its plot
carries the ground range \(\rho = R\cos\varepsilon\) and the height
\(h_r + R\sin\varepsilon\) with their errors. A cosecant-squared beam does not,
and the slant range stands in for the ground range, as it does on a
two-coordinate radar.

## Filters

`simulation.tracker.filter` chooses one of three.

**`kalman`** (default). A constant-velocity filter on
\([x, y, \dot x, \dot y]\) that takes the converted plot with its covariance.
The process noise is continuous white-noise acceleration (Bar-Shalom, Li &
Kirubarajan 2001),

\[
Q(\Delta t) = q\begin{bmatrix} \Delta t^3/3 & \Delta t^2/2 \\ \Delta t^2/2 & \Delta t \end{bmatrix}
\otimes I_2, \qquad q = \sigma_a^2 \cdot 1\,\mathrm{s},
\]

so the covariance added over a revisit interval does not depend on how many
simulation steps it is split into. \(\sigma_a\) is
`tracker.process_noise_mps2`, 10 m/s² unless given.

**`ekf`**. The same prediction; the update works on the polar measurement,
\(h(\mathbf{x}) = [\rho, \theta]\) about the radar, linearised at the predicted
position, with the azimuth innovation wrapped to ±180°. Close to the radar,
where the converted covariance is a poor description of a banana-shaped error,
it is the better of the two; at long range and small angle error they agree.

**`imm`**. An interacting multiple model filter (Blom & Bar-Shalom 1988) with
two models on \([x, y, \dot x, \dot y, \omega]\): constant velocity with
1 m/s² of process noise, and a coordinated turn that estimates the turn rate
\(\omega\) and carries `process_noise_mps2`. The models switch as a Markov
chain with mean sojourn times of 120 s in straight flight and 30 s in a turn,
so the transition probabilities follow from the time since the last plot
instead of being fixed per update. On a straight leg the quiet model has the
weight and the track is smooth; in a turn the weight moves to the turn model.
The track table shows the probability of the turn model.

A single filter has to carry the process noise of the worst manoeuvre at all
times. `close_air_combat`, where one target pulls 4.7 g, sets 40 m/s² by hand
for the Kalman filter; at 10 m/s² that filter loses the track about twenty
times in the 90 s of the run, the IMM once or twice or not at all. A test flies
such a turn with both filters at 40 m/s²: neither breaks the track, and on the
straight legs the IMM's error is the smaller by 15 % or more.

## Association

Each track has a gate: the plots whose normalised innovation squared,

\[
d^2 = \tilde{\mathbf z}^{\mathsf T} S^{-1} \tilde{\mathbf z}, \qquad
S = H P H^{\mathsf T} + R ,
\]

is below the 99.73 % point of χ² with two degrees of freedom. A track with one
plot has no velocity yet and uses a velocity gate instead,
\(|\mathbf z_2 - \mathbf z_1| \le v_{max}\,\Delta t + 3\sigma\), with
\(v_{max}\) = 2000 m/s; on its second plot it gets position from that plot and
velocity by differencing, with the covariance that follows from the two.

**`gnn`** (default): one plot per track, chosen so that the sum of \(d^2\) over
all pairs is smallest (the assignment problem, solved by the Hungarian method).
Established tracks choose first, then tentative tracks with a velocity, and
tracks with a single plot take what is left. Without the order, the wide gate
of a new track takes plots from the established track beside it.

**`pda`**: an established track uses every plot in its gate (Bar-Shalom, Daum &
Huang 2009). Plot \(i\) is the target's with probability

\[
\beta_i \propto P_D\,\frac{\mathcal N(\tilde{\mathbf z}_i; 0, S)}{\lambda_c},
\qquad \beta_0 \propto 1 - P_D P_G ,
\]

where \(\lambda_c\) is the density of false plots, which the engine computes
from the design \(P_{fa}\) and the size of a resolution cell at mid range, and
\(P_D\) = 0.9. The state becomes the weighted mixture of the updates with each
plot and of the prediction. One false plot beside the target then moves the
track a little instead of capturing it. Tentative tracks still go by nearest
neighbour, and with the IMM the track takes the likeliest plot.

## Life of a track

| State | Becomes | When |
|---|---|---|
| tentative | confirmed | `confirm_hits` plots within `confirm_window` looks (3 of 3) |
| tentative | dropped | two misses in a row, or the window passes without confirmation |
| confirmed | coasting | a look without a plot |
| coasting | confirmed | the next plot |
| coasting | dropped | `max_misses` looks without a plot (3), or no plot for 3.5 revisit periods |

A miss is charged only when the beam looked at the track's predicted position
in that step and the track has not already been updated during the scan.
Between beam passes a track is predicted and nothing else.

With false alarms on, a noise plot starts a tentative track. For that track to
be confirmed, two more noise plots have to fall inside its gate on the next two
scans, which at a \(P_{fa}\) of 10⁻⁶ is rare. With `clutter_alarms` on in spiky
clutter it is not; asking for more plots (4 of 6, say) brings the rate down at
the cost of a later first track.

The quality shown in the track table is the running share of looks that gave a
plot: each look moves it a quarter of the way to 1 or 0.

## Height

Where plots carry a height, the track has a second filter on
\([h, \dot h]\), decoupled from the plan position, with the same process noise.
The table shows the height and its standard deviation. At 100 km and 0.3° of
elevation error that is ±500 m: a search radar's height is coarse.

## Monopulse

With **Monopulse** on, the angles of a plot come from an amplitude-comparison
estimate instead of the beam-splitting one. Two Gaussian beams squinted by
\(\pm\theta_s\) give

\[
\varepsilon(\theta) = \frac{\Delta}{\Sigma} = \tanh\!\left(\frac{4\ln 2\,\theta\,\theta_s}{\theta_3^2}\right),
\qquad k_m = \frac{4\ln 2\,\theta_s}{\theta_3},
\]

linear near boresight and saturating off axis, with \(k_m\) = 1.6. Thermal noise
gives \(\sigma_\theta = \theta_3 / (k_m\sqrt{2\,\mathrm{SNR}})\) (Barton 2005),
applied to \(\varepsilon\) before the inversion, with the SNR of one pulse.

## How good the tracks are

Two questions, two tools.

*Is the filter consistent?* The normalised estimation error squared,
\((\mathbf x - \hat{\mathbf x})^{\mathsf T} P^{-1} (\mathbf x - \hat{\mathbf x})\),
of a filter whose covariance is honest averages the number of states. The tests
run each of the three filters over repeated straight courses and hold the
average inside its χ² bounds.

*Is the picture right?* The OSPA distance of Schuhmacher, Vo & Vo (2008)
compares the set of established tracks with the set of targets: tracks and
targets are paired so that the distances, each cut off at \(c\) = 2 km, are
smallest, and every target without a track and every track without a target
counts as one cut-off:

\[
d = \left[\frac{1}{n}\left(\min_{\pi}\sum_{i=1}^{m} \min(d_{i,\pi(i)}, c)^2 + (n - m)\,c^2\right)\right]^{1/2},
\qquad m \le n .
\]

One number in metres then charges position error, missed targets and false
tracks together. The **Tracking accuracy** tab plots it against time, once per
scan, for one run or as the mean and the 10th to 90th percentile band of
repeated runs with different seeds; `radarsim.simulation.analysis.tracking_accuracy_runs` does the same from
Python.

## Limits

- Plan-position tracking with height beside it, not a three-dimensional filter:
  a climbing target's ground speed is tracked, its climb only through the
  height filter.
- Range rate is measured by the radar but not used by the tracker, neither in
  the update nor to tell plots apart.
- Association is global nearest neighbour or PDA. There is no joint PDA and no
  multiple-hypothesis tracking, so closely spaced targets swap and merge tracks;
  `drone_swarm_saturation` shows how often.
- No track-to-clutter-map logic, and nothing recognises a repeater's false
  echo or a chaff cloud for what it is.
- With range ambiguity unresolved, plots are at the apparent range and so are
  the tracks.

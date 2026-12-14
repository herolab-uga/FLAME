# Physical deployment

What is needed to run the same policy on a robot, and how the physical
evaluation is structured.

## Interfaces

The policy consumes a `DataPlane`. On the robot it is assembled by
`flame/realworld/graph_adapter.py` from three streams:

* camera poses and a metric occupancy map from a mapping system;
* labelled instance masks from an open-vocabulary segmenter;
* RSSI readings timestamped in the same clock as the poses.

`to_observations` projects masks into the world frame and hands them to the same
incremental graph the simulator uses, so the association rules, the region
partition and the resulting graph are identical in both settings.
`build_data_plane` assembles the result. Nothing downstream can tell a simulated
plane from a physical one.

No particular mapping or segmentation package is assumed. The adapters take
plain records - a mask with a label, a depth image with an intrinsic matrix, an
occupancy grid with an origin and a resolution.

## Configuration

`flame/realworld/config.py` holds the platform settings: 0.05 m map resolution,
0.22 m/s maximum translation, 0.8 rad/s maximum rotation, 640 x 480 RGB-D at
30 Hz, semantic graph updates at 1 Hz, RSSI at 2 Hz, 0.30 m obstacle clearance
and 0.35 m goal tolerance. They mirror the simulated sensing configuration,
which is what allows a policy pretrained only in simulation to be evaluated
without a change of interface.

## Measurement handling

RSSI arrives on its own timer, so a reading is attached to the interpolated pose
at its timestamp rather than to the most recent pose update
(`flame/realworld/rssi_sync.py`). Sources use fixed channels during a collection
and the receiver orientation and height are held constant.

A dense reference pass uses about 0.25 m spacing and is repeated when packet
loss opens a gap wider than 0.5 m. A reference cell takes the median of the
readings within 0.2 m, which suppresses short transients without smoothing away
the spatial variation being measured. Cells that received no reading are left
unmeasured rather than interpolated: an interpolated value would make an
unmeasured cell look measured.

## Experiment structure

The physical evaluation mixes two kinds of run and they support different
claims, so they are reported separately.

*Executed episodes* are genuine closed-loop question-conditioned navigation:
every action the model selects is physically carried out, observations are
collected along the route, and the data plane is updated before the next
decision. These are the only basis for an embodied score. Both systems start a
trial from the same initial data plane and pose, so trajectories are paired at
initialisation; after the first action the two visit different places by
construction, so the pairing is on initial conditions rather than on collected
observations.

*Replay-evaluated questions* are answered against the final data plane of an
executed episode with no further motion. That is fixed-evidence reasoning over
real perception, not closed-loop navigation, and no embodied score is computed
for it.

Initial conditions should span an empty plane with no semantic graph, in which
provisional frontier regions are the action space until rooms are observed, and
at least one partially and one well sampled plane.

## Counterfactual conditions

A physical counterfactual is enacted before its dense reference field is
collected, so the target is a measured field rather than a simulator output. For
an oracle re-simulation control, geometry comes from a surveyed floorplan and
material labels from manual annotation with the eight-class vocabulary;
attenuation coefficients, source power and the path-loss exponent stay at their
defaults and are not fitted to the measurements, and the dense reference is used
only for evaluation.

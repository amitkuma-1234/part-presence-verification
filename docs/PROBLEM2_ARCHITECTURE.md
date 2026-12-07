# Problem 2: are the present parts at the right place and the right size?

![architecture](problem2_architecture.png)

## What Problem 1 already gives us
The Problem 1 pipeline already produces three things that Problem 2 needs: a cleaned per-part stencil mask, a robust global CAD-to-photo translation, and a per-part residual offset (`residual_offset_px` in the results). On the provided photos this offset is up to about 20 px even for the complete part, which is the CAD-to-photo mismatch (perspective, tolerances, no calibration). That number is exactly why Problem 2 needs a proper pose and an uncertainty budget: without them a 20 px offset cannot be called a defect.

## Pipeline
1. **Capture.** One to three fixed views, ideally with a scale reference (a marker, or the known box width) and optionally a depth sensor or stereo pair. A single view cannot see protrusion height or whether a bolt is tilted along the viewing axis; a second view or depth can.
2. **Pose.** Estimate the 6-DoF pose of the whole assembly from the box silhouette and bolt-centre keypoints with PnP, then refine by render-and-compare (silhouette plus oriented-edge chamfer, the same oriented-edge score used in Problem 1). Rigid assembly pose is solved once; parts are then compared *relative to the box*, so camera placement stops mattering.
3. **Expected render.** Render the CAD at that pose with per-part IDs, depth and normals. This yields, per part, the expected outline, centroid, ellipse axes and hex orientation.
4. **Real segmentation.** Segment each part in the photo with a promptable segmenter (SAM-class) using the expected render as the prompt, then snap boundaries to oriented edges. Parts that Problem 1 marked absent are skipped.
5. **Metrics per part:** centroid offset (px converted to mm with the scale reference), mask IoU, ellipse major/minor axis (washer outer diameter separates M8 from M10), hex head rotation, apparent size, and with depth the standoff height.
6. **Uncertainty budget.** Propagate pose reprojection error, boundary error, lens distortion and scale error into an error bar per metric. Measure these on known-good parts instead of assuming them.
7. **Rule engine.** Per part class tolerance, and a verdict only when the deviation exceeds tolerance plus uncertainty: OK, Misplaced, Wrong size, Missing, or Uncertain (sent for human review). This keeps false alarms low.
8. **Report.** Overlay with offset arrows, table in mm, pass/fail, JSON for downstream systems.
9. **Feedback.** Reviewer verdicts on Uncertain cases recalibrate thresholds; synthetic defects (CAD parts shifted, rotated, swapped for the wrong size) give training data and regression tests without needing real faulty parts.

## Failure modes and mitigations
| Risk | Mitigation |
|---|---|
| Pose error mistaken for displacement | compare relative to the box, report error bars, Uncertain band |
| Single view cannot see depth | second view or depth sensor; flag depth-only checks as unverified |
| Painted-over or visually similar parts | outline-coverage and texture evidence from Problem 1 gate every geometric check |
| Hidden parts | reported as not verifiable, never as absent |
| Lighting changes | all comparisons are self-referenced to paint in the same photo; contrast-relative thresholds |

## Suggested validation
Collect 20-50 known-good and deliberately shifted/wrong-size assemblies, measure the real offset with calipers, and report detection rate and false-alarm rate per tolerance.

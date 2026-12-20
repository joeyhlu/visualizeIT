# Studio V2 camera tracking

## Try it

Follow the [Windows setup](../README.md#run-visualizeit-ar-studio-locally). Select **Camera / photo**, then **Start camera**. Choose **Flat** for a box or card and **Cylinder** for a can. Measure the width of the selected area, enter it in centimeters, and box the printed surface while it faces the camera. Avoid reflections, repeated stripes and background around the edges. Click **Lock selection**.

Keep the original print in view as you move. A front photograph cannot tell Studio what the back of a can looks like. Return to a previously seen angle, or use **Select again** to attach the design to a different face.

| Studio feedback | Meaning |
| --- | --- |
| Current lock | The engine used for this selection. Changing the radio button affects the next lock. |
| Points | Inlier correspondences supporting the current measurement. They may appear during RECOVERING, before Studio shows the design. A high count alone cannot establish which panel is visible. |
| Learned views | Additional angles retained in memory for the current lock. **Reset tracking** clears them. |
| RECOVERING | The tracker is checking a potential return before showing the design again. |
| LOST | The current frame did not establish a usable pose. Bring the original print back into view. |
| STALE | The live frame or reply has aged past 250 ms. Studio clears the live overlay and its feedback until a fresh response arrives. |

Leave **Foreground mask** enabled for the composited preview. The optional pose-only 3D preview omits foreground masking and target depth. You can pause to edit a frame. Prepared CAD playback uses previously analyzed poses. Opening a photo uses the single-image path. Neither measures live-camera tracking speed.

### If the design disappears

* **Waiting for new camera frames** means Studio has stopped receiving fresh video. Check the camera preview and use **Stop camera** and **Start camera** to reconnect if it stays frozen.
* **Tracking is catching up with the camera** means video is still arriving, but Studio has no sufficiently recent result to show. Hold the label steady and check the times under **Tracking details**. A late reply cannot restore an expired overlay.
* For **LOST**, turn the original print back toward the camera. If the label is small in the frame, move closer, reduce glare and use **Select again**. The box must cover at least 32 × 32 pixels in the captured image.

## How a camera frame moves through Studio

Studio has one shared workspace and one active tracking session. A camera lock starts from a single photograph, a selection rectangle, the surface type and its measured width. The tracker estimates the position and orientation of that surface relative to the camera.

| Stage | Responsibility |
| --- | --- |
| Browser (`bench/studio_ui.html`) | Capture a JPEG and its timestamp. Keep one request in flight. While it runs, the camera can advance past frames that Studio never submits. |
| Local server (`bench/studio_server.py`) | Validate the frame order, dimensions and time, and estimate the camera matrix from the field of view. One graphics worker owns the session, design and placement. |
| Session (`bench/live_pipeline.py`) | Pass the frame to the tracker. For the composited preview, apply foreground masking and render the design at the verified pose. |
| Surface tracking (`bench/instant_target.py`) | On a flat surface, follow image points and solve for the plane’s pose. On a cylinder, `bench/fast_tracker.py` follows 3D surface points and `bench/relocalizer.py` searches for the print when tracking fails. |
| Verification (`bench/camera_tracking.py`, `bench/instant_target.py`, `bench/motion_model.py`) | Check the measurement, print identity and continuity. V2 can measure again or match a verified view. Motion prediction can guide the search. A live overlay requires a measured pose. |
| Display (`bench/studio_ui.html`) | Show the returned image or draw the optional 3D preview from pose data. Clear expired live results at 250 ms. |

The server retains the last frame for placement edits and snapshots. Prepared CAD playback reads saved measurements and can render ahead. Camera tracking must obtain its measurements from the incoming frames.

## What changed

Studio uses `tracking_engine: "v2"` by default for `live_camera: true`. Send `"classic"` for the previous behavior. Photo requests reject explicit V2. The Python factories `InstantSurfaceTarget.from_snapshot` and `LiveARSession.from_instant_target` still default to Classic. V2 requires synchronous updates. Both camera engines suppress unmeasured poses.

* The tracker can retain up to six views with descriptors tied to the selected surface. Learning requires consecutive timed measurements, sufficient support and a check against the original photograph. Suspect measurements and explicit tracking masks prevent learning. A stored view supplies matches for a new pose solve only when the original bank has no solution. The gallery stays in memory until reset or a new selection.
* Studio's foreground mask controls rendering. A hand covering part of the print can still contribute keypoints inside the selection, so a recovered view must also match the original print. Keep the label clear while showing the tracker new angles.
* For flat surfaces, V2 checks for a sudden jump when fewer than one third of the previous points support the pose. If detail away from those points contradicts the jump, the tracker can match the previous frame’s print again. This `planar_chain` repair needs at least twice as many inliers, lower reprojection error, a plausible step and agreement with the surrounding image. The two views must overlap, and another visible panel can veto the change. The repair counts toward the limit of three consecutive frame-to-frame matches and cannot teach the gallery.
* A turn can leave too few points to follow a flat face. If a plausible match to the preceding frame fails the print detail check, V2 can pick new corners on the last verified face and track them forward and back (`planar_flow`). Both fits need at least 24 distinct points. They must agree on the center within two input pixels and explain at least 80% of each other’s points within 2.5 pixels. V2 repeats the print detail check on the new fit and still requires overlap and identity checks. The repair uses the same three-match limit and cannot teach the gallery.
* With fewer than 24 points on the preceding face, a 7 × 7 tracking window can follow points along just one edge. If the fits agree but the design center falls less than two pixels inside the outline of the supporting points, V2 tries one 11 × 11 measurement from the same original corners with a shallower image pyramid. The new fit must pass every check, including the two-pixel margin. A mismatch in pose or print detail ends the attempt.
* With at least 24 previous points, the matched features can fill the entire textured area, leaving no independent samples to verify the print. V2 makes one 13 × 13 flow measurement at pyramid levels 1 and 0 only if the descriptor fit has a median reprojection error of at most one pixel and its 8 × 8 detail grid yields **zero usable sites**. Invalid geometry or even one usable site rules out this retry. The new corners start on the last confirmed face, without using the descriptor motion to guide them. The flow fit needs a median error of at most 1.5 pixels, the same two-pixel margin, and separate confirmation from the print. A scene cut or competing panel can still veto it.
* Two faces of a carton can carry the same logo. When fewer than 24 tracks remain from the previous flat face and the estimated position moves by at least 10% of the camera depth, V2 checks whether the surrounding scene continues. A new descriptor match also needs detail from the previous print away from the fitted points. At **15% of depth or more**, even ordinary optical flow with many surviving tracks needs that independent detail. If the evidence is missing, the original photo must confirm the face. A failed check clears the tracks and hides the overlay.
* When more than 250 ms separates two timed planar captures, V2 discards the old tracks and checks the print again. A fresh, strong match can still recover immediately. A weaker match cannot carry the previous lock across the gap. This can cause a brief disappearance during a capture stall.
* For cylinders, V2 can retry a sharp drop in support with an 11 × 11 optical-flow window (`narrow_flow`). A second search tries several rotations and vertical scales (`surface_flow`). A local affine fit can refine the two strongest proposals to account for shear. Reflections, extreme stretching and fits supported by fewer than 24 points are rejected.
* A single fresh ORB match can survive even as the tracked points slip off the print. V2 can replace such a fit only on a previously repaired lock, with at least 24 inliers but less than two thirds of the previous support, when the original print fails to confirm it. A stronger 11 × 11 measurement must lower the median reprojection error. A separate 9 × 9 measurement must agree: each pose must explain at least 80% of the other window’s points within 2.5 input pixels at resolutions up to 720p. Both must retain at least two thirds of the prior support and pass the motion and original-print checks. Any candidate or ambiguity from a fresh descriptor search vetoes the replacement. The two windows use the same images, so their inlier counts are never added together.
* A proposed image transform only tells the tracker where to look. It must measure the tracks again in both directions, solve the pose, and verify the original print. Replacing an existing fit requires more support and at least two thirds of the prior inliers. Immediately after a descriptor relock, transformed flow cannot replace an existing fit. A flow repair never renews the descriptor lifetime.
* At a steep angle the broad artwork check is unreliable. A transformed search cannot displace an ordinary fit with at least 24 inliers there, except when the previous repair already requires print verification and the ordinary fit fails it. After a steep-angle repair, the tracker checks the center of the original print on every flow update until it gets a fresh lock. This helps detect points sliding together around the rim. It can also hide the design when a hand covers the center, even if the edges remain visible.
* During that verification period, if support collapses again and no fresh descriptor supports the ordinary fit, V2 can refit the strongest rejected `surface_flow` measurement once. This uses all its original observations, a tighter reprojection threshold (two pixels at 720p) and the same motion limits. The median error must fall, support must still meet the replacement threshold, and the original print must confirm the new pose.
* If that tighter fit passes the geometric checks but fails print verification, V2 can measure the motion once more at full resolution. It pairs each surface point with its measured pixel in the preceding image. Missing or duplicate anchors cancel the attempt. It aligns the images and tracks the points again with an 11 × 11 window, without downsampling. This solve must have more inliers than the tighter fit and a lower median error than the original fit. It must also pass the motion and original-print checks on its own. The tracker never combines the inlier counts or adds the repaired view to the gallery.
* While that print is still clear, V2 can replace the repaired tracks with a new match against the original photo. It starts checking after six frames without a descriptor refresh, then every third frame while the flow remains stable. The fresh pose must be unambiguous, have at least 16 distinct matching pixels and agree with the measured position, depth, orientation and print. A failed search leaves the existing checks in force. The extra search can increase response time.
* Both the composite and pose-only paths report `tracking_engine`, `tracking_method`, `tracking_inliers` and `tracking_views`. These fields describe the measurement. Foreground occlusion can still hide the artwork.

### Live processing

After five consecutive timed losses, V2 can skip a repeated full search on a nearly unchanged image. For flat surfaces the loss must also exceed the tracker’s coast and fade interval, with no points left to follow. A change in camera geometry, an explicit tracking mask or a sufficiently large image change forces normal processing. The tracker keeps checking active tracks and pending cylinder identity decisions.

V2 compares an 80 × 60 grayscale thumbnail with the last full search. On the first submission after that search, a small pan can move a bright edge across the image. If the mean absolute change is below 24 gray levels, each 5 × 5 tile can match a patch up to three samples away in either direction. The adjusted mean must be below 12 and every tile below 48. The next submission uses only the original comparison at fixed positions.

A small returning label can resemble nearby texture and escape this check. A skipped search advances the clock and reports `LOST` with no pose. The next search runs by the third submission or on the first frame at least 180 ms after the last search, whichever comes first.

When a full cylinder search is needed, several reference views can suggest different poses. On small camera images, V2 can now test those poses and their pooled matches in parallel when at least one view has enough matches to attempt a solve. Up to four workers run the existing checks. Studio waits for the batch and considers the results in the original order, so the first worker to finish cannot decide a tie. This changes the time spent solving poses; extracting and matching the image features still comes first.

Studio encodes small camera frames (up to 480 × 360 pixels by area) immediately before sending them. This avoids waiting for a browser callback but occupies the main thread during encoding. Larger images still use asynchronous encoding. Both paths use the same JPEG quality as before. The 250 ms limit starts at video presentation and includes encoding, transfer, tracking and display.

## Reproduce the synthetic checks

From the project or extracted Studio directory:

```powershell
.\.venv\Scripts\python.exe scripts\check_studio_camera.py
.\.venv\Scripts\python.exe -m unittest bench.test_instant_target.TestFlowRetryOptIn bench.test_instant_target.TestCameraViews bench.test_studio_server
```

The comparison renders the same textured surfaces for each engine and supplies identical RGB images and capture times. It counts missing visible overlays, inaccurate placements, paint during a blackout and changed pixels outside the surface separately. The known geometry matches the tracker's model by construction. This is a functional control with no physical camera.

Both engines passed on both surfaces: 7/7 movement frames, 12/12 turns, 6/6 rolls and 5/6 frames after a blackout. Both withheld the first frame back. Neither painted during the blackout or outside the surface. Separate tests temporarily remove the original descriptor bank to exercise learned-view recovery while keeping the original print checks active.

## Replay the five recordings

With the local HOPE showcase cache installed, run:

```powershell
.\.venv\Scripts\python.exe scripts\bench_camera_v2.py --output camera-results.json --timings camera-timings.json
```

Use `--cache PATH` if the cache is outside `.cache/hd-showcase`. The five directories are `hope-obj02-bbq`, `hope-obj07-corn`, `hope-obj17-oj`, `hope-obj05-pudding` and `hope-obj26-tomato`. Each needs its manifest, RGB frames, visible masks, PLY mesh with UV coordinates and scoring annotations. A separate CAD texture is optional for this check. The ZIP includes the comparison script. It does not download the recordings.

The script decodes each 480 × 360 JPEG once for both engines. It locks on frame zero, scores the next 119 frames per clip, and advances timestamps by 50 ms with no drops. The JSON includes the selection, camera matrix, input hashes, probe counts and per-frame measurements. The 20 Hz clock is simulated. This test measures coverage on the recordings, independently of the computer's ability to present frames on time.

The optional `--timings` file records each engine’s display state, tracking method and milliseconds spent on tracking, occlusion, compositing and the complete session step. It excludes the initial lock, JPEG processing, transport and browser display. Use a different file from `--output` so timing variation stays separate from placement measurements.

## How recorded frames were scored

The development set contains five recordings: BBQ, Corn, orange juice, Pudding and Tomato. A through K are historical request schedules over those recordings. Two extra runs shift the selection box two pixels right and two pixels up. Repeated schedules and selection changes stress the same scenes. They do not increase the number of independent recordings. The fixed-clock script above uses every frame, so its totals differ from the historical replay.

The phase names refer to fixed source frame ranges in the recording driver: **steady** 0–9, **movement** 10–23 and **turn** 24–119. They are approximate descriptions of the action. Historical schedules can include a new submission of frame zero after the lock. The fixed-clock benchmark always starts scoring at frame one.

Each comparison fixes the lock image, submitted image bytes, frame order, timestamps, intrinsics, selection and mask settings. The tracker gets the one-photo registration and incoming frames. The scorer uses the annotated mesh, poses and visible mask only after tracking. Raw recordings, annotations and browser logs stay outside the distribution.

An accurate placement requires a painted overlay, a visible center and at least seven visible probes out of nine. Both the center error and the mean error across visible probes must be at most 10 pixels at 720p equivalent. A withheld visible frame counts as a miss. A center-only result with too few visible probes gets no full-placement credit. Each source frame contributes its last response per schedule to accuracy. Every response, including duplicates, is checked for hidden-target paint and mask spill. Spill counts pixels outside the visible object mask that changed by more than 10 levels in any RGB channel.

## Results on the development recordings

The following counts measure tracking and rendering before the browser checks the age of the response. Every visible frame with a missing or inaccurate overlay counts against the score. The fixed clock and the historical schedules sample the same recordings differently. For results that include skipped frames and display deadlines, see [what Chrome actually displayed](#what-chrome-actually-displayed).

| Fixed clock, 20 Hz | Classic | V2 `538dfdb` | V2 `dcd648f` through `c1d2db2` | Current V2 |
| --- | ---: | ---: | ---: | ---: |
| Steady | 45/45 | 45/45 | 45/45 | 45/45 |
| Movement | 58/70 | 65/70 | 65/70 | 65/70 |
| Turn | 23/103 | 23/103 | 26/103 | 29/103 |
| All visible | 126/218 | 133/218 | 136/218 | 139/218 |

Seven gains came from one movement of the Tomato can. Classic withheld frames 10–16. V2 recovered at frame 10, matched the original photo again at frame 16 and stayed within the placement limit through frame 28. This raised the Tomato score from 21/49 to 28/49.

V2 `dcd648f` recovered orange juice frames 27–29, taking the carton from 26/33 to 29/33. The center and mean footprint errors were 3.35/4.49, 1.34/3.25 and 0.34/3.55 pixels respectively. V2 `538dfdb` withheld all three. These were consecutive frames from one turn. The other scores stayed at Corn 24/45, Pudding 21/44 and BBQ 34/47.

Compared with `c1d2db2`, only **Corn frames 25–27** changed in the fixed-clock report. The input hashes, geometry, annotations and Classic results matched. Corn went from 24/45 to 27/45. At frame 25 the ordinary fit dropped from 128 inliers to 68, including a single fresh match. The original print contradicted that fit. Two smaller tracking windows agreed, and a full descriptor search found no competing solution. V2 kept 114 measured points. The print check failed again at frame 28 and V2 hid the overlay.

| Corn frame | Measurement | Center / mean footprint error | Session step |
| --- | --- | ---: | ---: |
| 25 | `narrow_flow` | 3.53 / 3.60 px | 175.3 ms |
| 26 | `tracked` | 3.56 / 3.72 px | 15.4 ms |
| 27 | `surface_flow` | 3.70 / 9.19 px | 59.6 ms |

Across all five clips, Classic withheld 90 visible frames, `538dfdb` withheld 83, `c1d2db2` withheld 80 and current V2 withheld 77. All misplaced BBQ frames 35 and 36, where the mean footprint errors were 10.47 and 12.79 pixels. All left the 377 hidden frames clear and produced zero spill pixels.

In 46 of the 103 turn frames, the center was visible but fewer than seven footprint samples were visible. Both engines withheld the overlay in all 46 cases. These frames stay in the denominator as misses. On the other 57 turns, V2 made 29 accurate placements, withheld 26 and misplaced two.

The fixed-clock placement report matched `4e3e5b2` byte for byte, both before and after the extra panel check. The separate timing report covers 595 session steps per engine. With the final tracker, median / 95th percentile times were **73.1 / 160.6 ms for Classic and 55.8 / 143.8 ms for V2**. Classic exceeded the simulated 50 ms interval on 448 steps and V2 on 312. Two Classic steps exceeded 250 ms, both unpainted: BBQ frame 97 (268.5 ms) and Tomato frame 44 (258.4 ms). No V2 step exceeded 250 ms. Recovering Corn frame 25 still took more than three frame intervals. A real-time browser waiting for that reply could skip several frames.

In the first run with the carton recovery, Classic took 76.0 / 176.9 ms and V2 took 50.1 / 156.6 ms. Classic exceeded 50 ms on 428 steps, V2 on 299. One Classic step exceeded 250 ms: it withheld Tomato frame 36 after 254.9 ms. All V2 steps finished within 250 ms. The three Corn steps took 137.1, 12.2 and 55.6 ms.

In the `4e3e5b2` run, Classic took 60.0/123.0 ms and V2 took 48.0/121.7 ms. No step exceeded 250 ms. Classic exceeded 50 ms on 385 steps and V2 on 282. The three Corn steps above took 150.8, 17.7 and 61.4 ms.

In the `c1d2db2` run, Classic took 61.3/126.8 ms and V2 took 46.0/122.1 ms. Only one step exceeded 250 ms: V2 withheld Corn frame 119 after 327.9 ms. In an earlier run, the same Classic code took 101.7 ms at the median and 201.3 ms at the 95th percentile. V2 `541de6a` took 92.6 ms and 218.4 ms. Six Classic steps and eleven V2 steps exceeded 250 ms, including a correct V2 placement on Tomato frame 13 at 252.2 ms. Counting it as a miss left 135/218. The change in Classic time shows why results from different runs need a separate timing comparison.

| Historical schedules A–K | Classic | V2 `dcd648f` | Current V2 |
| --- | ---: | ---: | ---: |
| Steady | 423/423 | 423/423 | 423/423 |
| Movement | 378/450 | 383/450 | 384/450 |
| Turn | 189/552 | 199/552 | 201/552 |
| All visible | 990/1,425 | 1,005/1,425 | 1,008/1,425 |

The 18 additional accurate placements over Classic came from ten distinct frames: Corn 25–28, Tomato 10, 14 and 17, and orange juice 23, 24 and 26. Classic withheld 430 visible overlays and misplaced five. Current V2 withheld 414 and misplaced three. Turning was still the hardest part: V2 missed 351 of 552 visible placements during turns.

Ten gains came from Corn, five from Tomato and three from orange juice. The three carton placements were the only changes from `dcd648f` in A–K. No response in A–K used `learned_view`. The synthetic tests demonstrate that fallback separately.

The two shifted selections scored 101/155 for Classic and 111/155 for V2. All ten gains came from the Corn recording. Across the 3,653 original and 368 shifted requests, neither engine painted on a hidden target or spilled pixels outside the visible mask. V2 retained every placement that passed the Classic threshold. Among the 990 accurate Classic placements in A–K, footprint error increased on 55 and decreased on 30. The mean rose from 2.65 to 2.68 pixels.

### Matched replay through T

Across **8,108 requests on 23 schedules** (106 locks), current V2 gained 79 accurate placements over Classic across 32 distinct source frames. It lost one, Tomato 17 on O, for a net gain of 78. The gain over the previous V2 build was three placements, all from one carton movement. Run T added 448 requests to the historical comparison below. It introduced no further changes between V2 builds.

| Last response per visible frame | Classic | V2 `4e3e5b2` | Current V2 |
| --- | ---: | ---: | ---: |
| Steady | 917/917 | 917/917 | 917/917 |
| Movement | 811/985 | 848/985 | 849/985 |
| Turn | 371/1,176 | 409/1,176 | 411/1,176 |
| Total accurate | 2,099/3,078 | 2,174/3,078 | 2,177/3,078 |
| Withheld | 958 | 896 | 893 |
| Painted over the error limit | 21 | 7 | 7 |
| Painted with too few visible probes | 0 | 1 | 1 |

All 2,817 painted V2 replies used measured poses. No reply painted on any of the 4,376 hidden-target requests or changed a pixel outside the mask. The placement totals include responses that a live browser could discard for age. They also count the same source frame again when it appears on a different schedule.

**Counting accurate replies that exceeded 250 ms on the server as misses** gives 2,088 for Classic, 2,173 for `4e3e5b2` and 2,175 for current V2. Both V2 builds had ten late replies. Two current replies carried accurate overlays: BBQ frame 20 on B (280.9 ms) and BBQ frame 9 on C (257.3 ms). The earlier build had one late accurate overlay, orange juice frame 22 on S. All three new placements on R met the server deadline.

The final replay took longer overall. Median / 95th percentile server time went from 52.6 / 129.3 ms to 54.5 / 135.1 ms. The 3,559 flat-surface requests took 175.8 seconds on `4e3e5b2` and 191.8 seconds on current V2. The 4,549 cylinder requests took 268.0 and 268.2 seconds respectively. The runs were timed separately. These measurements do not establish a consistent speedup.

### Separate 720p masking check

The foreground mask timing test measures 24 estimates on a synthetic CAD scene. It failed twice on the current build: median times of 9.23 and 8.03 ms exceeded the unchanged 8 ms limit. The other 34 tests in that group passed on both attempts.

We then ran the entire group four times in this order: `4e3e5b2` (5.36 ms), current V2 (5.31 ms), current V2 (5.04 ms) and `4e3e5b2` (4.32 ms). All 35 tests passed each time. The estimator and test code were identical across builds. The repeated runs show timing variability, so the 8 ms target cannot be guaranteed under load.

### Matched replay through S

Across 22 schedules, we checked 101 locks and **7,660 requests** against the recorded inputs: 7,622 JPEGs and 38 PNGs. This includes A–S, both shifted selections and the earlier 319-request run. The schedules reuse the same five development recordings.

| Last response per visible frame | Classic | V2 `4e3e5b2` | Current V2 |
| --- | ---: | ---: | ---: |
| Accurate during steady views | 869/869 | 869/869 | 869/869 |
| Accurate during movement | 774/939 | 806/939 | 807/939 |
| Accurate during turns | 357/1,115 | 393/1,115 | 395/1,115 |
| Total accurate | 2,000/2,923 | 2,068/2,923 | 2,071/2,923 |
| Withheld | 902 | 847 | 844 |
| Painted over the error limit | 21 | 7 | 7 |
| Painted with too few visible probes | 0 | 1 | 1 |

Only [orange juice frames 22, 25 and 26 on R](#why-chrome-missed-every-orange-juice-turn-on-r) changed between the two V2 builds. All three went from withheld to accurate. The remaining 7,657 responses matched apart from timing, including duplicates. All 2,672 painted responses had measured poses. V2 left all 4,122 hidden-target requests clear and produced zero spill pixels.

Compared with Classic, current V2 gained 72 accurate placements across 31 distinct frames and lost one placement, Tomato 17 on O. Of the three gains on R, only frame 22 adds a new source frame to that comparison. V2 already gained frame 25 on M and frame 26 on D and O.

**Fewer accurate replies met the server deadline in the first replay with carton recovery.** Counting late replies as misses gave 2,067/2,923 for `4e3e5b2` and 2,061/2,923 with the recovery. We recorded these times before adding the extra identity check for large jumps. This checks server time alone. Encoding in the browser, transport and drawing also use the 250 ms budget.

| Server replay through S | V2 `4e3e5b2` | First carton recovery | Final V2 with panel check |
| --- | ---: | ---: | ---: |
| Median / 95th percentile | 52.7 / 129.4 ms | 70.0 / 167.5 ms | 54.2 / 133.4 ms |
| Replies over 250 ms | 10 | 43 | 9 |
| Late replies with paint | 1 | 11 | 2 |
| Late replies with accurate placements | 1 | 10 | 2 |
| Accurate within the server deadline | 2,067 | 2,061 | 2,069 |

All 11 late overlays in the recovery replay had the same poses and pixels as in `4e3e5b2`. Nine accurate ones were on BBQ, and one was orange juice frame 23 on N (273.0 ms). The remaining one, Tomato 10 on L, also exceeded the placement error limit. In the older run the one late overlay was orange juice frame 22 on S. The three new placements on R all finished within budget.

Adding the panel check preserved every pose and rendered image from the first recovery replay across all 7,660 requests. The builds ran at different times. Even on the 4,287 cylinder requests, which cannot take the new planar path, median server time rose from 54.9 to 73.4 ms in the first recovery run. The separate [Chrome runs](#what-chrome-actually-displayed) include display time and use different submission schedules.

### Earlier matched results: `c1d2db2` to `4e3e5b2`

Across A–R, the two shifted selections and the earlier 319-request schedule, the engines received **96 locks and 7,147 matching requests**. We checked the archived input bytes (7,109 JPEGs and 38 PNGs), timestamps, camera geometry, selections and mask settings. Only timing fields changed. The poses, tracking states, inlier counts and rendered images matched on every request, including duplicates. The three new Corn placements occurred only on the fixed clock.

| Last response per visible frame | Accurate | Withheld | Over limit | Too few probes to score a painted frame |
| --- | ---: | ---: | ---: | ---: |
| Steady | 822/822 | 0 | 0 | 0 |
| Movement | 756/881 | 123 | 2 | 0 |
| Turn | 372/1,046 | 668 | 5 | 1 |
| Total for either build | 1,950/2,749 | 791 | 7 | 1 |

All 2,510 painted responses had measured poses. Neither build painted on any of the 3,831 hidden-target requests or changed pixels outside the visible mask. Five of the seven placement errors were on BBQ. The others were Tomato frame 10 on L and Corn frame 11 on O. Corn frame 30 on O had too few visible probes.

Classic scored 1,883/2,749 on those same schedules: 822 steady, 725 movement and 336 turn placements. It withheld 846 overlays and misplaced 20. Both V2 builds gained 68 accurate placements over Classic across 30 distinct source frames. They also lost one Classic placement, Tomato frame 17 on O. The resulting net gain of 67 includes repeated observations of the same five recordings.

Median / 95th percentile server times were 53.7 / 129.3 ms for `c1d2db2` and 52.4 / 122.0 ms for `4e3e5b2`. Seven replies exceeded 250 ms in the earlier build and four in `4e3e5b2`. Only one carried an overlay: Tomato frame 26 on M took 250.8 ms with `c1d2db2`. Counting late replies as misses gives 1,949 and 1,950 accurate placements respectively. These runs took place at different times. The [repeated timing comparison on Q](#timing-the-cylinder-searches-on-q) shows why the aggregate times alone cannot establish a speedup.

### Server processing time

These times include decoding the request and encoding the response. The replay used the same 3,653 A–K requests in each run. All rendered RGB images and poses matched between `538dfdb` and `dcd648f`, including duplicates. The improvement on carton frames 27–29 between those builds came from the separate fixed-clock test.

| A–K server time | Classic | V2 `538dfdb` | V2 `dcd648f` | V2 `541de6a` | V2 `c1d2db2` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Median | 86.6 ms | 92.0 ms | 79.7 ms | 84.0 ms | 55.1 ms |
| 95th percentile | 192.6 ms | 198.5 ms | 173.7 ms | 190.6 ms | 132.8 ms |
| Replies over 250 ms | 41 | 53 | 22 | 41 | 5 |
| Of those, replies containing an overlay | 9 | 9 | 2 | 5 | 0 |

Counting accurate final responses that took over 250 ms as misses leaves 996/1,425 accurate placements for `538dfdb`, 1,003 for both `dcd648f` and `541de6a`, and 1,008 for `c1d2db2`. All five late replies in the `c1d2db2` run had no overlay. These counts are upper bounds for the same request schedule. Capture, transfer and display also consume part of that time.

Most processing time went to searches while the target was lost. The 2,356 `LOST` replies consumed 284.5 of 347.8 seconds with `538dfdb` and 245.0 of 298.8 seconds with `dcd648f`. In 96 of those requests, `dcd648f` spent under 4 ms on tracking. Median server time for that subset fell from 111.9 to 4.5 ms. V2 `541de6a` spent 260.1 of 318.4 seconds on 2,353 `LOST` replies. V2 `c1d2db2` spent 168.7 of 209.0 seconds on the same 2,353 replies. Machine load varied between runs.

A separate profile of schedule K counted 11 deferred searches in 366 requests. Those 11 replies took a median of 83.5 ms with `538dfdb` and 4.1 ms with `dcd648f`. All 11 returned the same unpainted image. The other requests took longer in this profile, leaving the total almost unchanged at 29.6 versus 29.7 seconds. Most frames still required a full search.

### What changed on individual frames

On schedule K, Classic placed the Corn label 10.26 pixels from the annotated center on frame 25 and 27.45 pixels away on frame 28. V2 brought those errors down to 2.85 and 3.89 pixels, with mean footprint errors of 4.16 and 5.72 pixels. On the next submitted frame, the print no longer confirmed the pose and Studio withheld the overlay.

In a discarded experiment, relying on flow support alone after a repair led to 204 pixels of spill across responses on schedule F. With the continuing print check, V2 recovered Corn frames 25–27 with no spill and stopped painting at frame 28. The two schedules use different intervening frames and timestamps. A successful repair on one schedule can still fail on another.

On schedule J, both engines placed the BBQ design center within 2.25 pixels on frame 34, but the footprint error was 10.61 pixels. This counts as an inaccurate placement.

An additional schedule, L, captured 374 requests in Chrome. Replaying those requests produced 96/143 accurate visible placements with Classic and 99/143 with V2 `dcd648f`. On orange juice frames 19 and 20, center errors fell from 24.17 and 24.54 pixels to 1.92 and 1.81. V2’s footprint errors were 2.41 and 2.36 pixels. On frame 19, the tracker had dropped from 58 points to 12 before finding 38 matches against the previous frame. This comparison uses the server responses for the same requests; L is separate from A–K.

Schedule L also showed a slowdown. The 95th percentile rose from 183.4 ms with `538dfdb` to 223.0 ms with `dcd648f`. Two accurate responses exceeded the deadline on the server alone: BBQ frame 35 (275.8 ms) and orange juice frame 19 (266.7 ms). Counting those as misses leaves 97/143, compared with 99/143 for `538dfdb`. The poses and rendered images matched across those two builds on all 374 requests.

An isolated repeat of L reproduced every pose and image. Its 95th percentile was 173.3 ms, and orange juice frame 19 took 182.5 ms. All 99 accurate placements finished within the server budget. The one late overlay was on Tomato frame 10, which already exceeded the placement error limit. The timing difference between these runs shows why a single replay cannot establish a consistent speedup.

### Earlier recoveries in `541de6a`

Schedule M is the 401-request trace captured with `dcd648f`. Across schedules A–M and the two shifted selections, `dcd648f` and `541de6a` received the same 4,796 requests. Only six responses changed pose or pixels, all from withheld to accurate. These cover five distinct source frames in two recordings. Orange juice frame 23 appears twice because schedules D and M reached it by different paths.

| Schedule and frame | Measurement | Inliers | Center / footprint error | Server time |
| --- | --- | ---: | ---: | ---: |
| D · Orange juice 23 | `planar_flow` | 28 | 1.55 / 2.43 px | 220.1 ms |
| D · Orange juice 24 | `planar_ippe` | 27 | 1.56 / 2.56 px | 22.0 ms |
| D · Orange juice 26 | `planar_ippe` | 23 | 1.97 / 2.81 px | 19.3 ms |
| L · Corn 27 | `surface_flow` | 72 | 2.60 / 5.46 px | 136.4 ms |
| M · Orange juice 23 | `planar_flow` | 28 | 2.35 / 3.15 px | 198.3 ms |
| M · Orange juice 25 | `planar_ippe` | 28 | 2.45 / 3.28 px | 19.4 ms |

On L the can turned after a repair at frame 25. The tighter fit confirmed the print at frame 27. Frame 29 was withheld. On M, just two ordinary tracks survived the carton’s movement from frame 21 to 23. A match with 29 inliers lacked independent print detail. The first flow fit put the center 8.24 pixels outside its support. The wider window put it 2.50 pixels inside, and the print check passed. Ordinary tracking continued through frame 25 on M and 26 on D. Both withheld frame 27. The two frame 23 results count as movement and the other four as turns.

On L, accuracy rose from 99 to 100/143. The 95th percentile for `541de6a` was 203.5 ms. BBQ frames 32 and 35 exceeded 250 ms on the server, leaving 98 accurate placements within budget. Tomato 10 was late and misplaced. On M, Classic scored 94/149, `dcd648f` scored 100/149 and `541de6a` scored 102/149. The 95th percentile rose from 162.0 to 184.2 ms. Counting late replies as misses leaves 99 and 100 accurate placements for the two V2 runs. Neither replay showed hidden paint or mask spill.

At the fixed clock, one fresh ORB match at Corn 25 contradicted the alternative pose. Earlier builds kept that match and withheld the overlay. On M, Pudding had too few usable tracks at frames 11 and 27, BBQ’s footprint error reached 12.37 pixels at frame 35, and Tomato lacked matches at frame 30.

### Remeasuring the Corn turn at full resolution

On M, `541de6a` lost the print at Corn frame 27. Even 100 optical-flow inliers could not confirm it. A tighter fit retained 78 inliers and still failed verification. Aligning the two images from measured pixels and tracking again at full resolution gave 83 inliers and passed the original-print check. The tracker also placed the design correctly on the next submission, frame 29. At frame 31 it withheld the overlay again.

| M · Corn | Inliers | Center / footprint error | Server time |
| --- | ---: | ---: | ---: |
| 27 | 83 | 2.94 / 5.31 px | 76.1 ms |
| 29 | 57 | 1.18 / 3.43 px | 43.4 ms |

These two frames raised accuracy on M from 102 to **104/149** and accurate turns from 19 to 21. Counting late server placements as misses gave 100 and 103 respectively. These are replay results. The original browser run used `dcd648f`.

On schedule P the same source frame 27 followed a different sequence of requests. The new measurement retained only 81 points against 86 for the tighter fit. V2 withheld the overlay, and the score stayed at 118/162. The new measurement helps one specific turn and still needs the original print to be visible.

### Earlier matched results: `541de6a` to `c1d2db2`

Across A–P, the two shifted selections and the earlier 319-request schedule, **only two of 6,225 responses changed pose or image**. Both were the Corn placements on M. No previously accurate placement was lost. These schedules reuse the five recordings.

| Same 6,225 requests | `541de6a` | `c1d2db2` |
| --- | ---: | ---: |
| Accurate visible placements | 1,722/2,431 | 1,724/2,431 |
| Withheld on visible frames | 701 | 699 |
| Over the error limit / too few probes | 7 / 1 | 7 / 1 |
| Hidden-target paint / spill pixels | 0 / 0 | 0 / 0 |
| Server median / 95th percentile | 80.8 / 186.7 ms | 54.0 / 129.9 ms |
| Replies over 250 ms | 62 | 6 |
| Accurate within the server deadline | 1,712 | 1,723 |

The only late overlay in the `c1d2db2` run was an unchanged placement on Tomato frame 26 on M (250.8 ms). Both new placements finished within 250 ms. Timing accounts for nine of the eleven additional in-budget placements.

### How much work did the tracker skip?

In an initial profile of P, `541de6a` spent 21.29 seconds on 258 `LOST` replies. Extracting RootSIFT features took 11.67 seconds, matching took 4.68 seconds and solving pose hypotheses took 2.27 seconds. This made repeated feature extraction the largest cost.

We replayed P’s 428 requests twice per build, reversing the order for the second round and using two OpenCV threads throughout. **Every rendered image matched.** In each round V2 deferred 49 searches, up from 13. The number of `LOST` requests that ran RootSIFT fell from 244 to 208. The longest deferral was two submissions, 131.6 ms after the last search.

| Round and run order | Build | Median / 95th percentile | Time on `LOST` replies | All replies |
| --- | --- | ---: | ---: | ---: |
| 1 · First | `c1d2db2` | 52.6 / 151.0 ms | 21.42 s | 26.55 s |
| 1 · Second | `541de6a` | 55.7 / 129.7 ms | 19.80 s | 24.27 s |
| 2 · First | `541de6a` | 53.4 / 124.4 ms | 19.31 s | 23.57 s |
| 2 · Second | `c1d2db2` | 48.5 / 126.7 ms | 16.98 s | 21.42 s |

V2 skipped 37 searches that ran previously and ran one that was previously skipped. On the 37 newly deferred replies, median time fell from 65.19 to 5.26 ms in round one and from 60.70 to 4.49 ms in round two. Including the one extra search, those 38 requests saved 2.40 and 2.26 seconds respectively. Only one newly deferred image had a visible target, Pudding frame 44. The previous search had also failed there. V2 searched again at frame 46.

Other work varied enough to reverse the overall result. In round one the remaining `LOST` replies took 4.03 seconds longer with `c1d2db2`. Two unpainted replies exceeded 250 ms, on Pudding 27 and Tomato 29. No replies exceeded 250 ms in the other three runs. Both rounds reduced the number of searches, but neither improved the 95th percentile.

### Where turn frames went on Q

On Q, the `c1d2db2` Chrome run, **49 visible turn frames were skipped**. The preceding request returned `LOST` for 42 of them and `TRACKING` for seven. Some requests spanned several skipped frames. The 42 skips followed 29 distinct requests with a median browser request time of 104.2 ms. The log establishes which request preceded a skip. It cannot separate time spent waiting for that response from camera sampling and browser scheduling.

Another **35 turn frames were submitted and withheld**. All returned `LOST`. Seventeen searches failed to find the print again, twelve planar fits failed verification, four frames had too few correspondences, one pose jumped too far and one lacked feature coverage. Their median browser request time was 90.4 ms. Of the 84 skipped or withheld frames, 45 had fewer than seven visible probes. Only seven skipped frames and two withheld frames passed the `c1d2db2` fixed-clock test.

After removing overlaps, 39 distinct `LOST` requests were associated with those misses. A replay with 12 OpenCV threads spent 3.33 seconds on them: 1.59 seconds extracting RootSIFT features, 0.58 seconds matching and 0.62 seconds solving poses. All 39 searches had different input images. Five repeated the preceding image, but the tracker had deferred the search on that preceding request, so there were no features from it to reuse. Widening the pan search in a simulation would have deferred only one of the 39 searches. V2 keeps the same search deadlines.

### Timing the cylinder searches on Q

We replayed the same 448 requests twice per build with 12 OpenCV threads, reversing the order in round two. The 31 requests that used parallel pose checks in `4e3e5b2` define the comparison group for both builds. The solve column measures elapsed time for the whole batch, including worker startup and shutdown. All four runs reproduced the original images, tracking states and methods. No response exceeded 250 ms.

| Round and order | Build | Pose checks on 31 requests | Total time on those 31 | Total time on all 448 |
| --- | --- | ---: | ---: | ---: |
| 1 · First | `4e3e5b2` | 857 ms | 2.90 s | 22.03 s |
| 1 · Second | `c1d2db2` | 1,170 ms | 3.06 s | 21.60 s |
| 2 · First | `c1d2db2` | 1,156 ms | 3.04 s | 20.95 s |
| 2 · Second | `4e3e5b2` | 888 ms | 3.01 s | 22.57 s |

Nine of the 39 `LOST` requests associated with missed turns used the parallel checks. They accounted for seven withheld turns and preceded 14 skipped turns. On those nine requests, solving poses was the largest cost in the initial profile (442 ms, compared with 356 ms for feature extraction). Solving those batches took 411 versus 292 ms in round one and 383 versus 319 ms in round two, with `c1d2db2` listed first. Elapsed time across all 39 requests fell from 3.38 to 3.22 seconds in round one and rose from 3.22 to 3.46 seconds in round two.

To isolate the cost of the pose checks, we also ran each batch four times on the same points and pixels, including worker startup and shutdown. The table adds the elapsed times at each position in that sequence.

| Same inputs, in execution order | Serial | Parallel | Parallel | Serial |
| --- | ---: | ---: | ---: | ---: |
| All 31 eligible batches | 1,126 ms | 699 ms | 633 ms | 927 ms |
| Nine associated with missed turns | 424 ms | 233 ms | 218 ms | 352 ms |

Parallel checks took 35% less time across the 31 batches. All four passes returned the same 15 pose hypotheses in the same order, with identical inliers and geometry. The nine batches associated with missed turns returned no valid pose in any pass. Parallelism reduced the cost of rejecting those matches. The replay still reproduced all 448 original images.

**The pose checks were faster, but both complete Q replays took longer.** Feature extraction remained the largest cost. Six of the seven skipped turns that passed the earlier fixed-clock test followed a request that was still tracking. Faster searches after a loss could help only part of this gap.

### Why Chrome missed every orange juice turn on R

On R, Chrome skipped 41 visible turn frames before submission. For 36 of them the preceding request returned `LOST`; for five it returned `TRACKING`. The 36 skips followed 29 distinct requests with a median browser request time of 102.8 ms. Some requests spanned several frames. The logs cannot tell us how much each skip depended on server time, camera sampling or browser scheduling.

V2 withheld another 43 turns, all `LOST`, with a median request time of 83.3 ms. Twenty searches failed to find the print, 13 planar fits failed verification, five searches were deferred, three frames had too few correspondences, one cylinder repair failed verification and one pose solve failed. Of the 84 skips and holds, 46 had too few visible probes for a placement score. Six skipped and five withheld turns passed the fixed-clock test.

After removing overlaps, 46 distinct `LOST` requests accounted for the 43 holds and preceded the 36 skips. Replaying R with 12 OpenCV threads reproduced all 474 images. Those 46 requests took 4.50 seconds, including 2.27 seconds extracting RootSIFT features, 0.76 seconds matching and 0.60 seconds solving cylinder poses.

Orange juice accounted for six of the eleven missed turns that passed at the fixed clock. Chrome skipped frames 24, 27 and 29 and V2 withheld 25, 26 and 28. The other five misses were Tomato 25–28 and Corn 27.

The tracker had already lost the carton during movement. At frame 19, it had 38 matches. The next submission was frame 22, 119 ms later. Only six ordinary tracks survived. Matching the previous face gave 29 distinct inliers with a median error of 0.48 pixels, but left no independent detail samples to check the print. The fallback pointed to a competing panel and the tracker cleared the lock’s active points.

On the same submissions, the new measurement followed 34 fresh corners. The design center fell 4.9 input pixels inside their outline, and seven of eight independent print samples agreed. The next two submissions retained 18 and 14 inliers. The tracker withheld the next frame, 28. These are three observations of one carton movement. The recovery cannot place an overlay on a skipped frame.

| R · Orange juice, server replay | `4e3e5b2` | Current V2 | Center / footprint error at 720p | First replay | Final replay |
| --- | --- | --- | ---: | ---: | ---: |
| 22 · Movement | Withheld | `planar_flow` | 2.29 / 2.85 px | 135.8 ms | 98.5 ms |
| 25 · Turn | Withheld | `planar_ippe` | 4.53 / 5.04 px | 88.4 ms | 59.2 ms |
| 26 · Turn | Withheld | `planar_ippe` | 5.46 / 5.42 px | 96.7 ms | 55.3 ms |

Rescoring the saved images against the annotated mesh confirmed all nine probes were visible on each of the three frames. The overlay changed 259, 238 and 219 pixels respectively above the scoring threshold. None fell outside the visible mask. All nine probes were still visible at frame 28, where the tracker withheld the overlay. That frame counts as a miss.

### Did recovering the carton save time?

We replayed the 102 orange juice requests on R twice per build, reversing the order for the second round. These timings isolate the recovery change, before the additional panel check. Each column gives the combined time for the indicated requests.

| Round and order | Build | Frames 22, 25 and 26 | All requests from 22 through 33 | Whole clip |
| --- | --- | ---: | ---: | ---: |
| 1 · First | Carton recovery | 250 ms | 623 ms | 5.12 s |
| 1 · Second | `4e3e5b2` | 359 ms | 581 ms | 5.36 s |
| 2 · First | `4e3e5b2` | 304 ms | 529 ms | 5.03 s |
| 2 · Second | Carton recovery | 248 ms | 681 ms | 5.59 s |

The recovery saved time on the three new placements in both rounds. The next failed attempt on frame 28 took about twice as long, and two requests for frame 33 needed additional feature searches. Over the whole clip the recovery reduced `LOST` responses from 72 to 69, with no consistent speedup. Only one reply expired in the repeats: an unpainted frame 38 at 255.6 ms in round two.

On N, both builds used the existing retry for sparse tracks at orange juice frame 23. The same pose and pixels took 283.7 and 147.3 ms on `4e3e5b2`, and 180.4 and 150.4 ms with the recovery. The original 273.0 ms reply remains a miss in the deadline count.

## What Chrome actually displayed

Chrome fed the five recordings into Studio in real time, with the foreground mask on and V2 selected. No physical camera was accessed. The source advanced at 20 frames per second for six seconds per recording. Studio could skip frames while waiting for a response. The runs used the same source recordings and lock images. Their request schedules differed, so the change in coverage includes differences in which frames the browser submitted.

For each source frame, the display score uses the last reply Chrome drew. A missing draw counts as a miss even if the reply arrived within 250 ms. The placement and spill checks compare the returned composite with the annotation for its own captured frame, before JPEG compression for display. They do not measure where the moving object was at the instant the browser drew that frame. Only V2 ran in the browser. Classic and earlier builds replayed the same requests; their results on the displayed subset do not predict their own display timing.

| Accurate overlays after lock | Steady / 45 | Movement / 70 | Turn / 103 | Total / 218 |
| --- | ---: | ---: | ---: | ---: |
| `538dfdb` | 37 | 33 | 13 | 83 |
| M · `dcd648f` | 38 | 39 | 17 | 94 |
| N · Recovery changes | 40 | 44 | 22 | 106 |
| O · With panel and timing checks | 34 | 30 | 12 | 76 |
| P · Same build, separate run | 42 | 47 | 24 | 113 |
| Q · `c1d2db2` | 43 | 46 | 18 | 107 |
| R · `4e3e5b2` | 43 | 47 | 19 | 109 |
| S · Carton recovery | 42 | 50 | 21 | 113 |
| T · Carton recovery and panel check | 43 | 42 | 16 | 101 |

### Run T: where the 117 misses came from

Chrome skipped 68 visible frames, and V2 withheld the design on 49 others. All 101 visible frames where Chrome showed the design passed both placement checks. No overlay appeared on a hidden target or spilled outside the mask. One reply arrived after 248.6 ms and never reached the display. It contained no overlay and the target was already hidden (Pudding frame 62), so it contributes nothing to visible coverage.

| Turn frames by recording | Accurate in Chrome T | Skipped | Withheld |
| --- | ---: | ---: | ---: |
| BBQ | 3/24 | 9 | 12 |
| Corn | 3/22 | 9 | 10 |
| Orange juice | 2/10 | 5 | 3 |
| Pudding | 3/21 | 9 | 9 |
| Tomato | 5/26 | 10 | 11 |
| All turns | 16/103 | 42 | 45 |

All 16 accurate turns also passed at the fixed clock. Of the 13 other fixed-clock successes, Chrome skipped eight and V2 withheld five. Eight of those 13 were on BBQ. Of the 46 turn frames with too few visible probes, Chrome skipped 22 and V2 withheld 24.

BBQ accounted for the largest drop from S to T. On S the tracker retained 76 inliers at frame 26, and Chrome showed every frame from 27 through 34 accurately. On T the tracker retained 30 inliers at 26. Chrome drew that frame at age 161.4 ms, skipped 27 and 28 and next submitted frame 29, with a 125 ms gap between captures. V2 lost the print there. It also withheld 31 and 34, and Chrome skipped 30, 32 and 33.

On orange juice, Chrome went directly from frame 19 to 22 in 137.5 ms. The two JPEGs matched R byte for byte. Both runs had 38 inliers at frame 19, but they reached that frame through different earlier submissions. The estimated camera depth there was 39.5 cm on R and 38.8 cm on T. At frame 22 ordinary tracking retained 31 points on T, versus six on R.

Chrome displayed frame 24 with center / footprint errors of 2.29 / 3.39 pixels and frame 26 three times, ending at 1.76 / 3.25 pixels. V2 withheld frame 27. Neither turn used the new measurement.

### Earlier runs on the same recordings

On S, Chrome drew 507 of 508 replies after setup. One unpainted reply for Corn frame 25 arrived at 317.1 ms and expired. No other reply went undrawn. Chrome skipped 49 visible frames, and V2 withheld 55 placements on frames that reached the screen. Every displayed overlay passed both placement checks. No overlay appeared on a hidden target or spilled outside the visible mask.

| Turn frames by recording | Accurate in Chrome S | Skipped | Withheld | Expired |
| --- | ---: | ---: | ---: | ---: |
| BBQ | 11/24 | 4 | 9 | 0 |
| Corn | 1/22 | 10 | 10 | 1 |
| Orange juice | 2/10 | 2 | 6 | 0 |
| Pudding | 2/21 | 6 | 13 | 0 |
| Tomato | 5/26 | 12 | 9 | 0 |
| All turns | 21/103 | 34 | 47 | 1 |

Chrome showed the carton on frames 24 and 26. The center / footprint errors were 2.78 / 3.40 and 2.11 / 3.12 pixels respectively. Chrome skipped frame 25 and drew frame 26 twice. V2 lost the print at frame 27.

The images for frames 19 and 22 matched across R and S. On S the interval between them was longer (164 ms), but Chrome submitted frame 21 in between. Both builds followed 12 points at frame 21 and 36 at frame 22 without the new measurement.

We also tried two artificial changes to the request order. Inserting S’s frame 21 into R let both builds keep the carton through frame 26 using ordinary flow. Removing frame 21 from S also left both builds accurate through 26. The extra view helped on R, but the earlier tracking history mattered too. These two trials measured pose only and contribute nothing to the Chrome or replay totals.

All 21 turns that Chrome displayed accurately on S also passed at the fixed clock. Of the other eight fixed-clock successes, Chrome skipped Corn 26–27, Pudding 26 and orange juice 25. The Corn 25 reply expired, and V2 withheld orange juice 27–29. The 46 turns with too few visible probes accounted for 19 skips and 27 withheld overlays.

On R, Chrome displayed all 469 replies after setup. It skipped 61 visible frames before submission, and Studio withheld 48 overlays. Every displayed overlay passed both placement checks. There was no hidden-target paint or mask spill.

| Turn frames by recording | Current V2, fixed clock | Accurate in Chrome R | Skipped in R | Withheld in R |
| --- | ---: | ---: | ---: | ---: |
| BBQ | 11/24 | 12/24 | 7 | 5 |
| Corn | 4/22 | 3/22 | 9 | 10 |
| Orange juice | 6/10 | 0/10 | 4 | 6 |
| Pudding | 3/21 | 3/21 | 7 | 11 |
| Tomato | 5/26 | 1/26 | 14 | 11 |
| All turns | 29/103 | 19/103 | 41 | 43 |

Of the 29 accurate turns at the simulated clock, 18 reached the screen accurately on R. Chrome skipped six and V2 withheld five, including Corn frame 27. Chrome also showed BBQ frame 35 within the limit (5.58/7.74 pixels), a frame that failed the fixed-clock footprint check.

On Q, Chrome skipped 67 visible frames. One reply arrived late (Tomato frame 47 at 281.5 ms), and V2 withheld 43 visible overlays. Every displayed placement passed both error checks. There was no hidden-target paint or spill. Of 103 visible turn frames, 49 were skipped, one arrived late and 35 were withheld. The remaining 18 were accurate. The track on Corn reached frame 25 and was lost at frame 27. The gain on M did not repeat on Q.

Of the 26 turn frames `c1d2db2` placed accurately at the simulated 20 Hz clock, Chrome displayed 17 accurately on Q. Seven never reached the screen. V2 withheld the design on orange juice frame 29 and Tomato frame 27. Chrome also showed one accurate placement that the fixed-clock replay missed, Corn frame 25. The order and spacing of requests affect the measurements as well as the number of frames displayed.

On O, Chrome skipped 101 visible frames before submission. Three visible replies arrived after 250 ms. A fourth, Tomato frame 20, arrived at 249.4 ms and never reached the display. Studio checks the age again after decoding. V2 withheld 34 visible overlays. Two drawings exceeded the error limit: Corn frame 11 (3.27/10.05 pixels) and BBQ frame 36 (29.72/29.18). Corn frame 30 had a center error of 2.84 pixels but too few visible probes for a footprint score. All three count as misses. No drawing changed a pixel outside the mask or appeared on a hidden target.

Of the 103 turn frames on O, Chrome skipped 60 and discarded two late replies. V2 withheld 27, misplaced one and lacked enough visible probes to score one. The remaining 12 were accurate. The largest decline from N came on BBQ: 14 accurate placements across all phases, down from 34. Chrome skipped 24 visible BBQ frames on O, up from eight on N.

On P, Chrome skipped 61 visible frames and discarded one late reply on Tomato frame 10. V2 withheld 43 visible placements. All displayed placements passed both error checks. Neither O nor P painted a hidden target or spilled pixels outside the mask. Those two runs used identical Studio code, recordings, initial selections and lock images. They show how much coverage can vary as processing time changes which frames reach the tracker.

Schedule N tested the two recovery changes before the additional checks for panel switches and capture stalls. Chrome showed 22 accurate turns: BBQ 12, Corn 3, orange juice 3, Pudding 3 and Tomato 1. Across all phases, Chrome showed just 8 accurate placements on Tomato’s 49 visible frames, skipping 32. Replaying N with the final checks reproduced every displayed pose and all 137 painted images.

### Which gains came from tracking?

On T, Classic scored **99/155** and both V2 builds scored **106/155**. The two V2 builds produced identical poses, tracking states and pixels on all 448 requests, including setup and duplicates. On the subset Chrome actually drew after setup, counting all 218 visible source frames, Classic would have placed 94 accurately and both V2 builds placed 101. The seven gains over Classic were Corn 25–26 and Tomato 10, 12, 14, 16 and 20. The carton recovery on R did not repeat on T.

Median / 95th percentile server times on T were 69.3 / 170.1 ms for Classic, 51.0 / 126.1 ms for `4e3e5b2` and 61.6 / 148.1 ms for current V2. Two Classic replies and one current V2 reply exceeded 250 ms, all without paint. The late V2 reply was Pudding frame 62 (250.6 ms). That timing comes from replaying the request separately from the browser run.

On S, Classic scored **117/174** and both V2 builds scored **118/174**. Using only the submissions Chrome drew after setup, with all 218 visible frames in the denominator, gives 112 for Classic and 113 for both V2 builds. V2 recovered Tomato frame 10 (3.24 / 4.23 pixels). A separate center-only check flagged BBQ frame 35: Classic placed the center within 8.07 pixels, but its footprint error reached 12.10 pixels. Both V2 builds withheld that placement. All 513 responses matched between `4e3e5b2` and current V2 apart from timing. The four extra accurate displays from R to S therefore cannot establish an improvement from this change.

Server replay on S took a median / 95th percentile of 72.5 / 188.4 ms with `4e3e5b2`, 50.6 / 147.7 ms with the first carton recovery and 52.0 / 141.6 ms with the final panel check. Six older replies exceeded 250 ms, including one accurate placement on orange juice frame 22. The other two builds each had two late replies, all unpainted. Counting these as misses gives 117 versus 118 accurate placements. These runs were timed separately, and on R the timing difference went the other way.

Replaying R’s **474 requests** gave **107/162** accurate placements with Classic, **114/162** with both `c1d2db2` and `4e3e5b2`, and **117/162** with current V2. Only orange juice frames 22, 25 and 26 changed. They raised the turn count from 19 to 21 and reduced withheld placements from 48 to 45. Median / 95th percentile server times were 52.0 / 126.6 ms for `c1d2db2`, 51.4 / 113.1 ms for `4e3e5b2`, 52.4 / 132.4 ms for the first carton recovery and 53.2 / 144.3 ms with the final panel check. The only V2 server response over 250 ms was an unpainted `c1d2db2` reply on Corn frame 119.

Five requests were for setup. Using only the requests Chrome drew after setup and counting all visible source frames gives 102/218 for Classic, 109/218 for `c1d2db2` and `4e3e5b2`, and 112/218 for current V2. The first seven gains over Classic were Corn 25–26 and Tomato 10, 12, 14, 16 and 19. **The browser actually showed 109 accurate placements on R.** The three carton recoveries came from replaying that schedule with the updated tracker.

On Q, replaying all 448 requests gave **110/156** accurate placements with Classic and **112/156** with both `541de6a` and `c1d2db2`. The two V2 builds produced the same images and poses on all 448 requests. Median server time was 54.2 ms for `541de6a` and 51.3 ms for `c1d2db2`. The 95th percentiles were 118.9 and 118.1 ms. Both finished every server response within 250 ms.

Restricting Q to the frames Chrome displayed and counting every visible source frame after lock gave 105/218 for Classic and 107/218 for both V2 builds. V2 recovered Corn frame 25 (3.55/5.26 pixels) and Tomato frame 10 (3.27/4.16 pixels) over Classic. Chrome showed them at ages of 135.2 and 92.6 ms. Both tracks failed on the next submission. The two gains were already present in `541de6a`.

On O, replaying the 329 submitted requests gave 79/122 accurate placements with Classic, 82 with `dcd648f` and 84 with `541de6a` and current V2. Only two responses changed from `dcd648f`. The orange juice carton returned on frames 23 and 26, with center/footprint errors of 2.18/2.66 and 2.49/2.89 pixels. Chrome displayed them at ages of 176.3 and 67.9 ms.

Using only the requests Chrome displayed on O and counting every visible source frame after lock gives 71/218 for Classic, 74 for `dcd648f` and 76 for `541de6a` and current V2. On N the corresponding results were 100, 102 and 106. All lost coverage on O. The lower score on O reflects a different set of submitted and displayed frames. These runs cannot isolate how much of the timing difference came from the tracker.

The comparison against Classic flagged one lost placement on **Tomato frame 17**. Classic began recovering at frame 16 and placed the design at frame 17 with 0.49/4.26 pixels of error. V2 recovered frames 10 and 12, lost the print at 16, then waited for confirmation at 17. It matched Classic again at 20. Every Tomato pose, state and image on O matched across the three V2 builds.

Replaying P’s 428 requests gave 116/162 for Classic and 118 for all three V2 builds. The V2 builds produced identical poses and images, and all recovered Corn frames 25 and 26 over Classic. Restricting the comparison to the frames Chrome showed gave 111/218 for Classic and 113 for V2. The additional coverage from O to P cannot be credited to a tracking change.

Replaying all 353 requests from N with the same timestamps and JPEGs gave 105/146 accurate visible placements with Classic, 107/146 with `dcd648f` and 111/146 with current V2. Restricting the comparison to the requests Chrome actually showed and counting all 218 visible source frames after lock gave 100, 102 and 106 accurate placements respectively. **Four of the twelve additional placements from M to N came from better tracking on N.** The other eight are explained by the change in sampled frames when replaying `dcd648f`.

All four new placements came from the orange juice carton. The wider flow window recovered frame 23. Chrome next submitted frame 27, then 29 twice and 30. The previous V2 build `dcd648f` withheld all five responses. Current V2 withheld the next submission, frame 33. The table uses the last display of frame 29.

| Source frame | Center / footprint error | Age when displayed |
| --- | ---: | ---: |
| 23 | 2.10 / 2.59 px | 214.8 ms |
| 27 | 2.22 / 2.42 px | 111.8 ms |
| 29 | 2.41 / 2.66 px | 46.3 ms |
| 30 | 2.79 / 3.86 px | 148.4 ms |

The separate server replay of N took a median of 65.1 ms with `dcd648f` and 86.5 ms with `541de6a`. One unchanged, accurate placement on Tomato frame 25 took 255.0 ms in this replay. Counting it as a miss leaves 110/146. An earlier run with the same poses and images missed the deadline on BBQ frame 35 instead (271.6 ms).

### Earlier Chrome runs

On M, `dcd648f` skipped 74 visible frames, discarded three expired replies and withheld 46 overlays. BBQ frame 35 passed the center limit at 8.29 pixels but missed the footprint limit at 12.37. Classic produced the same pixels on that request. The earlier `538dfdb` run skipped 94 frames, discarded two expired replies and withheld 39 overlays, with no misplaced overlay.

Replaying all 401 requests from M produced 94/149 accurate visible placements with Classic and 100/149 with `dcd648f`. Restricting replay to the requests Chrome displayed gave 92/145 and 98/145. The six gains came from Corn frames 25–26 and Tomato frames 10, 12, 14 and 18. These counts include resubmissions of frame zero and use the last response per source frame. Classic replay followed V2’s schedule. An independently timed Classic browser session could submit different frames.

V2 `538dfdb` reproduced all 401 images, tracking states and methods of `dcd648f` on M. The rise from 83 to 94 accurate frames across those two real-time runs therefore shows a difference in which frames reached the screen. The recovery introduced in `dcd648f` helped only in the fixed-clock comparison.

For comparison, the `538dfdb` run submitted 319 requests. On that schedule Classic scored 85/129 and `538dfdb` scored 88/129. Filtering to displayed requests gave 82/124 and 85/124, with gains on Corn frames 25–27. Replaying those same 319 requests with `dcd648f` and current V2 produced identical images and poses, scoring 88/129 for both.

### Earlier comparison: `dcd648f` to `541de6a`

Across A–P, the two shifted selections and the earlier 319-request schedule, the comparison with `dcd648f` covered 6,225 requests. The tracker changed 13 responses. Every change recovered a previously withheld placement within the server’s 250 ms budget. Frame 29 appeared twice on N, so the 13 replies added **12 scored placements across eight distinct source frames**. Seven were from one carton turn and one was from the Corn can.

After counting only the last response per source frame on each schedule, accuracy rose from 1,710 to 1,722 out of 2,431 visible placements. Four gains were during movement and eight during turns. Withheld placements fell from 713 to 701. The same seven placements exceeded the error limit and one had too few probes. Neither build painted on a hidden target, spilled pixels or rendered a predicted pose. Counting late server responses as misses gave 1,704 and 1,712 accurate placements respectively. These totals reuse the five recordings and cannot establish performance on new objects.

### Age of displayed frames

| Real-time Chrome, after setup | Replies shown | With paint | Median age | 95th percentile | Maximum age | Refreshes showing `STALE` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `538dfdb` | 310/314 | 98 | 121.8 ms | 202.4 ms | 237.6 ms | 257/1,800 |
| M · `dcd648f` | 393/396 | 133 | 99.4 ms | 176.9 ms | 240.6 ms | 111/1,798 |
| N · Recovery | 343/348 | 137 | 106.7 ms | 203.2 ms | 246.4 ms | 264/1,799 |
| O · `541de6a` | 318/324 | 105 | 108.9 ms | 203.5 ms | 248.3 ms | 309/1,799 |
| P · `541de6a` | 422/423 | 163 | 92.8 ms | 161.4 ms | 233.9 ms | 90/1,800 |
| Q · `c1d2db2` | 442/443 | 152 | 83.9 ms | 162.4 ms | 241.2 ms | 59/1,800 |
| R · `4e3e5b2` | 469/469 | 151 | 78.3 ms | 159.4 ms | 230.9 ms | 33/1,800 |
| S · Carton recovery | 507/508 | 154 | 76.4 ms | 134.6 ms | 189.9 ms | 27/1,799 |
| T · With panel check | 442/443 | 140 | 86.4 ms | 156.4 ms | 234.9 ms | 41/1,800 |

These counts include duplicate submissions. The median age of replies with an overlay was 61.8 ms on T. All five stopped streams ended in `STALE` with saving disabled.

The median age of replies with an overlay was 56.0 ms on S. Corn accounted for 20 stale refreshes and Tomato for seven. All five stopped streams ended in `STALE` with saving disabled.

The median age of replies with an overlay was 51.2 ms on R. The browser could show `STALE` while waiting for the next camera image or result, even though each new result reached the display within 250 ms.

Q had fewer stale refreshes than P and a lower median age, yet displayed six fewer accurate placements. The median age of replies with an overlay was 51.1 ms. Tomato accounted for 34 stale refreshes and Corn for 18. Neither the number of replies nor their age alone tells us how often the design stayed on the label.

N showed more accurate placements but also more stale refreshes than M. Corn accounted for 103 stale refreshes and Tomato for 95, up from 21 and 67. All five expired replies came from those two recordings. Three were on visible frames and two on hidden frames. All five were `LOST`. A single late request can leave the display stale for several refreshes. Median age for replies with an overlay rose from 55.5 to 64.4 ms. Browser scheduling and system load vary across runs.

Tomato accounted for 158 stale refreshes on O and 52 on P. Median age for replies with an overlay was 73.3 ms on O and 52.1 ms on P. All five stopped streams in each run ended in `STALE` with saving disabled. Separate browser tests passed 105 checks across seven scenarios covering delayed replies, delayed image decoding, pause, a stopped stream, engine switching and the pose-only preview.

## Interruption checks

We tested the orange juice recovery on R with 13 variations. Only the original transition from frame 19 to 22 produced a measured `planar_flow` pose. The tracker withheld the overlay with a 251 ms gap, a tracking mask, disputed identity, a competing face, a scene cut, a spent chain budget, missing time, a skipped request ID, a disabled retry, missing confirmation or contradictory print detail. The recovery used one of the three allowed frame-to-frame matches and taught the gallery no new view.

We also cut from frames 19, 22, 25 and 26 to 64 submissions where the original face was hidden (61 distinct images). **Five of the 256 jumps initially painted the wrong face.** All five started at frame 19, before the recovery. Replaying those five with `4e3e5b2` gave exactly the same false poses. Ordinary optical flow retained 17–26 points while the background stayed continuous. The estimated position jumped by 16–26% of camera depth. Neither the original photograph nor independent detail from the previous face confirmed the new panel.

With the extra print check for large translations, V2 withheld all 256 jumps, cleared the active points and kept the genuine frame 22 recovery. These deliberate cuts are separate from the chronological replay, which showed no hidden-target paint.

The check also allowed a real jump on schedule E. From orange juice frame 12 to 14 the measured translation was 16.3% of camera depth. Independent print detail confirmed the change. The 29-inlier fit retained the previous build’s pose and pixels, with 2.16 / 5.62 pixels of center / footprint error.

At the fixed clock, only the unmodified Corn frame 25 test recovered the 114-point fit. V2 withheld the overlay with a full tracking mask, a 251 ms gap, failed print confirmation, conflicting artwork, a missing second flow measurement, a prior identity dispute or an ambiguous descriptor search. Clearing the prior repair flag in a separate control kept the ordinary fit and prevented replacement.

We interrupted Corn immediately after each of frames 24–27 with a blackout, the opposite side of the can or a different product. Across the 12 sequences V2 left all 72 interruption frames clear. On return it withheld the first frame and rendered measured poses on the next five in every sequence.

We repeated the approach to Corn frame 27 on M with five changes, one at a time. A full tracking mask or a 251 ms capture gap prevented the full-resolution retry. A simulated identity conflict, a failed original-print check or disabling the retry left the frame unpainted. Only the unmodified run recovered the 83-point placement. The same test on unmodified P withheld the design.

An abrupt cut from orange juice frame 21 to another printed face exposed six wrong-panel renders in 129 trials with `dcd648f`. Four came from new descriptor matches and two from ordinary optical flow. Current V2 rendered none of the 129. Extending the test to cuts after the recovered frames gave **0 renders in 547 trials** across 70 distinct hidden images, including the first 129 trials. Each trial starts from a copy of the same tracking state for its cut point. These are deliberately constructed jumps, separate from chronological playback.

On three schedules, a 251 ms gap before frame 23 previously let a 35-point match rotate the carton by about 94° despite failing the original print check. Current V2 withheld all three. At the recorded intervals it recovered frame 23 with 28 measured points. Full tracking masks and simulated conflicts with another face also blocked the recoveries. Similar panels moving within a continuous scene can still be difficult to distinguish.

In 27 controlled sequences, the tracker saw black frames, an unrelated object or the wrong side of the product, then saw the selected print again. V2 left all 264 negative frames clear. It painted on 120 of 147 return frames and recovered at least once in every sequence. In a separate test, switching from the orange juice label to a similar panel on the carton produced no render in 120 single-frame trials.

Another 15 sequences interrupted the tracker immediately after four cylinder repairs and one flat-surface repair. Three more interrupted it after the fresh match to the original Tomato photo at frame 16. Each interruption lasted six frames. V2 kept all 108 interruption frames clear. In all 18 sequences it withheld the first frame after the original print returned and painted on the next five. These checks measure whether the overlay disappeared and came back. The placement accuracy tables above use separate annotated measurements.

Nine more sequences interrupted the orange juice turn after frame 26, 27 or 29 with a blackout, a different product or the opposite side of the carton. All 54 interruption frames stayed clear. In every sequence V2 withheld the first genuine return and painted the following five frames.

To check the retries directly, we interrupted Corn after frames 25 and 27 on L, orange juice after frames 21, 23 and 25 on M, Corn after frames 27 and 29 on M, and orange juice after frames 22, 25 and 26 on R. Each cut point had three interruptions: a blackout, a different product and the opposite side. Across these 30 sequences, all **180 interruption frames** matched the incoming images pixel for pixel. V2 withheld the first return in every sequence and painted the next five, for 150 of 180 return frames.

The Corn recording also tests sensitivity to frame order and spacing. Replaying the first 38 requests of schedule K gave Classic 22/26 accurate visible placements and V2 24/26. Removing duplicate source frames gave 22/26 and 23/26. Keeping only even or odd requests gave both engines 14/16 or 13/17 respectively. These checks reuse the same inputs and do not count toward the main scores.

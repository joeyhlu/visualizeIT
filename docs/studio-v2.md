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
* A 7 × 7 tracking window can follow points along just one edge. If the fits agree but the design center falls less than two pixels inside the outline of the supporting points, V2 tries one 11 × 11 measurement from the same original corners with a shallower image pyramid. The new fit must pass every check, including the two-pixel margin. A mismatch in pose or print detail ends the attempt.
* Two faces of a carton can carry the same logo. When fewer than 24 tracks remain from the previous flat face and the estimated position moves by at least 10% of the camera depth, V2 checks whether the surrounding scene continues. A new descriptor match also needs detail from the previous print away from the fitted points. If that evidence is missing, the original photo must confirm the face. A failed check clears the tracks and hides the overlay.
* When more than 250 ms separates two timed planar captures, V2 discards the old tracks and checks the print again. A fresh, strong match can still recover immediately. A weaker match cannot carry the previous lock across the gap. This can cause a brief disappearance during a capture stall.
* For cylinders, V2 can retry a sharp drop in support with an 11 × 11 optical-flow window (`narrow_flow`). A second search tries several rotations and vertical scales (`surface_flow`). A local affine fit can refine the two strongest proposals to account for shear. Reflections, extreme stretching and fits supported by fewer than 24 points are rejected.
* A proposed image transform only tells the tracker where to look. It must measure the tracks again in both directions, solve the pose, and verify the original print. Replacing an existing fit requires more support and at least two thirds of the prior inliers. Immediately after a descriptor relock, transformed flow cannot replace an existing fit. A flow repair never renews the descriptor lifetime.
* At a steep angle the broad artwork check is unreliable. A transformed search cannot displace an ordinary fit with at least 24 inliers there, except when the previous repair already requires print verification and the ordinary fit fails it. After a steep-angle repair, the tracker checks the center of the original print on every flow update until it gets a fresh lock. This helps detect points sliding together around the rim. It can also hide the design when a hand covers the center, even if the edges remain visible.
* During that verification period, if support collapses again and no fresh descriptor supports the ordinary fit, V2 can refit the strongest rejected `surface_flow` measurement once. This uses all its original observations, a tighter reprojection threshold (two pixels at 720p) and the same motion limits. The median error must fall, support must still meet the replacement threshold, and the original print must confirm the new pose. The second fit reuses the same pixels and supplies no additional identity votes.
* While that print is still clear, V2 can replace the repaired tracks with a new match against the original photo. It starts checking after six frames without a descriptor refresh, then every third frame while the flow remains stable. The fresh pose must be unambiguous, have at least 16 distinct matching pixels and agree with the measured position, depth, orientation and print. A failed search leaves the existing checks in force. The extra search can increase response time.
* Both the composite and pose-only paths report `tracking_engine`, `tracking_method`, `tracking_inliers` and `tracking_views`. These fields describe the measurement. Foreground occlusion can still hide the artwork.

### Live processing

After five consecutive timed losses, V2 can skip a repeated full search on a nearly unchanged image. For flat surfaces the loss must also exceed the tracker’s coast and fade interval, with no points left to follow. V2 compares the whole frame and small regions against the last search. It still advances the clock and reports `LOST` with no pose. A change in camera geometry, an explicit tracking mask or a sufficiently large image change forces normal processing. The tracker keeps checking active tracks and pending cylinder identity decisions. A small returning label can escape the change check. The next search runs by the third submission or on the first frame at least 180 ms after the last search, whichever comes first.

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

The following counts measure tracking and rendering before the browser checks the age of the response. Every visible frame with a missing or inaccurate overlay counts against the score. The two comparisons sample the same recordings differently. Keep their totals separate.

| Fixed clock, 20 Hz | Classic | V2 `538dfdb` | V2 `dcd648f` and current |
| --- | ---: | ---: | ---: |
| Steady | 45/45 | 45/45 | 45/45 |
| Movement | 58/70 | 65/70 | 65/70 |
| Turn | 23/103 | 23/103 | 26/103 |
| All visible | 126/218 | 133/218 | 136/218 |

Seven gains came from one movement of the Tomato can. Classic withheld frames 10–16. V2 recovered at frame 10, matched the original photo again at frame 16 and stayed within the placement limit through frame 28. This raised the Tomato score from 21/49 to 28/49.

V2 `dcd648f` recovered orange juice frames 27–29, taking the carton from 26/33 to 29/33. The center and mean footprint errors were 3.35/4.49, 1.34/3.25 and 0.34/3.55 pixels respectively. V2 `538dfdb` withheld all three. These were consecutive frames from one turn. The other scores stayed at Corn 24/45, Pudding 21/44 and BBQ 34/47.

Across all five clips, Classic withheld 90 visible frames, `538dfdb` withheld 83 and both later builds withheld 80. All misplaced BBQ frames 35 and 36, where the mean footprint errors were 10.47 and 12.79 pixels. All left the 377 hidden frames clear and produced zero spill pixels.

In 46 of the 103 turn frames, the center was visible but fewer than seven footprint samples were visible. Both engines withheld the overlay in all 46 cases. These frames stay in the denominator as misses. On the other 57 turns, V2 made 26 accurate placements, withheld 29 and misplaced two.

The current fixed-clock report matched `dcd648f` byte for byte, including the scores, input hashes and geometry. In the separate timing report, Classic took a median of 101.7 ms and a 95th percentile of 201.3 ms over 595 session steps. Current V2 took 92.6 ms and 218.4 ms respectively. Six Classic steps and eleven V2 steps exceeded 250 ms before any browser overhead. One of these was an accurate placement, V2 on Tomato frame 13 at 252.2 ms. Counting it as a miss leaves 135/218. Neither engine sustained the simulated 50 ms frame interval.

| Historical schedules A–K | Classic | V2 `dcd648f` | Current V2 |
| --- | ---: | ---: | ---: |
| Steady | 423/423 | 423/423 | 423/423 |
| Movement | 378/450 | 383/450 | 384/450 |
| Turn | 189/552 | 199/552 | 201/552 |
| All visible | 990/1,425 | 1,005/1,425 | 1,008/1,425 |

The 18 additional accurate placements over Classic came from ten distinct frames: Corn 25–28, Tomato 10, 14 and 17, and orange juice 23, 24 and 26. Classic withheld 430 visible overlays and misplaced five. Current V2 withheld 414 and misplaced three. Turning was still the hardest part: V2 missed 351 of 552 visible placements during turns.

Ten gains came from Corn, five from Tomato and three from orange juice. The three carton placements were the only changes from `dcd648f` in A–K. No response in A–K used `learned_view`. The synthetic tests demonstrate that fallback separately.

The two shifted selections scored 101/155 for Classic and 111/155 for V2. All ten gains came from the Corn recording. Across the 3,653 original and 368 shifted requests, neither engine painted on a hidden target or spilled pixels outside the visible mask. V2 retained every placement that passed the Classic threshold. Among the 990 accurate Classic placements in A–K, footprint error increased on 55 and decreased on 30. The mean rose from 2.65 to 2.68 pixels.

### Server processing time

These times include decoding the request and encoding the response. The replay used the same 3,653 A–K requests in each run. All rendered RGB images and poses matched between `538dfdb` and `dcd648f`, including duplicates. The improvement on carton frames 27–29 between those builds came from the separate fixed-clock test.

| A–K server time | Classic | V2 `538dfdb` | V2 `dcd648f` | Current V2 |
| --- | ---: | ---: | ---: | ---: |
| Median | 86.6 ms | 92.0 ms | 79.7 ms | 84.0 ms |
| 95th percentile | 192.6 ms | 198.5 ms | 173.7 ms | 190.6 ms |
| Replies over 250 ms | 41 | 53 | 22 | 41 |
| Of those, replies containing an overlay | 9 | 9 | 2 | 5 |

Counting accurate final responses that took over 250 ms as misses leaves 996/1,425 accurate placements for `538dfdb` and 1,003 for both `dcd648f` and this build. The three new placements arrived within budget, but three more unchanged placements missed the deadline in this run. These counts are upper bounds for the same request schedule. Capture, transfer and display also consume part of that time.

Most processing time went to searches while the target was lost. The 2,356 `LOST` replies consumed 284.5 of 347.8 seconds with `538dfdb` and 245.0 of 298.8 seconds with `dcd648f`. In 96 of those requests, `dcd648f` spent under 4 ms on tracking. Median server time for that subset fell from 111.9 to 4.5 ms. The current run spent 260.1 of 318.4 seconds on 2,353 `LOST` replies. Load varies across runs. The retries add work on selected frames. These measurements show no consistent speedup.

A separate profile of schedule K counted 11 deferred searches in 366 requests. Those 11 replies took a median of 83.5 ms with `538dfdb` and 4.1 ms with `dcd648f`. All 11 returned the same unpainted image. The other requests took longer in this profile, leaving the total almost unchanged at 29.6 versus 29.7 seconds. Most frames still required a full search.

### What changed on individual frames

On schedule K, Classic placed the Corn label 10.26 pixels from the annotated center on frame 25 and 27.45 pixels away on frame 28. V2 brought those errors down to 2.85 and 3.89 pixels, with mean footprint errors of 4.16 and 5.72 pixels. On the next submitted frame, the print no longer confirmed the pose and Studio withheld the overlay.

In a discarded experiment, relying on flow support alone after a repair led to 204 pixels of spill across responses on schedule F. With the continuing print check, V2 recovered Corn frames 25–27 with no spill and stopped painting at frame 28. The two schedules use different intervening frames and timestamps. A successful repair on one schedule can still fail on another.

On schedule J, both engines placed the BBQ design center within 2.25 pixels on frame 34, but the footprint error was 10.61 pixels. This counts as an inaccurate placement.

An additional schedule, L, captured 374 requests in Chrome. Replaying those requests produced 96/143 accurate visible placements with Classic and 99/143 with V2 `dcd648f`. On orange juice frames 19 and 20, center errors fell from 24.17 and 24.54 pixels to 1.92 and 1.81. V2’s footprint errors were 2.41 and 2.36 pixels. On frame 19, the tracker had dropped from 58 points to 12 before finding 38 matches against the previous frame. This comparison uses the server responses for the same requests; L is separate from A–K.

Schedule L also showed a slowdown. The 95th percentile rose from 183.4 ms with `538dfdb` to 223.0 ms with `dcd648f`. Two accurate responses exceeded the deadline on the server alone: BBQ frame 35 (275.8 ms) and orange juice frame 19 (266.7 ms). Counting those as misses leaves 97/143, compared with 99/143 for `538dfdb`. The poses and rendered images matched across those two builds on all 374 requests.

An isolated repeat of L reproduced every pose and image. Its 95th percentile was 173.3 ms, and orange juice frame 19 took 182.5 ms. All 99 accurate placements finished within the server budget. The one late overlay was on Tomato frame 10, which already exceeded the placement error limit. The timing difference between these runs shows why a single replay cannot establish a consistent speedup.

### Where the new retries helped

Schedule M is the 401-request trace captured with `dcd648f`. Across schedules A–M and the two shifted selections, the two V2 builds received the same 4,796 requests. Only six responses changed pose or pixels, all from withheld to accurate. These cover five distinct source frames in two recordings. Orange juice frame 23 appears twice because schedules D and M reached it by different paths.

| Schedule and frame | Measurement | Inliers | Center / footprint error | Server time |
| --- | --- | ---: | ---: | ---: |
| D · Orange juice 23 | `planar_flow` | 28 | 1.55 / 2.43 px | 220.1 ms |
| D · Orange juice 24 | `planar_ippe` | 27 | 1.56 / 2.56 px | 22.0 ms |
| D · Orange juice 26 | `planar_ippe` | 23 | 1.97 / 2.81 px | 19.3 ms |
| L · Corn 27 | `surface_flow` | 72 | 2.60 / 5.46 px | 136.4 ms |
| M · Orange juice 23 | `planar_flow` | 28 | 2.35 / 3.15 px | 198.3 ms |
| M · Orange juice 25 | `planar_ippe` | 28 | 2.45 / 3.28 px | 19.4 ms |

On L the can turned after a repair at frame 25. The tighter fit confirmed the print at frame 27. Frame 29 was withheld. On M, just two ordinary tracks survived the carton’s movement from frame 21 to 23. A match with 29 inliers lacked independent print detail. The first flow fit put the center 8.24 pixels outside its support. The wider window put it 2.50 pixels inside, and the print check passed. Ordinary tracking continued through frame 25 on M and 26 on D. Both withheld frame 27. The two frame 23 results count as movement and the other four as turns.

On L, accuracy rose from 99 to 100/143. This build's 95th percentile was 203.5 ms. BBQ frames 32 and 35 exceeded 250 ms on the server, leaving 98 accurate placements within budget. Tomato 10 was late and misplaced. On M, Classic scored 94/149, `dcd648f` scored 100/149 and this build scored 102/149. The 95th percentile rose from 162.0 to 184.2 ms. Counting late replies as misses leaves 99 and 100 accurate placements for the two V2 runs. Neither replay showed hidden paint or mask spill.

The same can still failed at frame 27 on M. Even 100 flow inliers could not confirm the original print. At the fixed clock, a fresh descriptor at Corn 25 contradicted the alternative pose. On M, Pudding had too few usable tracks at frames 11 and 27, BBQ’s footprint error reached 12.37 pixels at frame 35, and Tomato lacked matches at frame 30. The retries leave those failures visible in the scores.

## What Chrome actually displayed

Chrome fed the five recordings into Studio in real time, with the foreground mask on and V2 selected. No physical camera was accessed. The source advanced at 20 frames per second for six seconds per recording. Studio could skip frames while waiting for a response. The runs used the same source recordings and lock images. Their request schedules differed, so the change in coverage includes differences in which frames the browser submitted.

| Accurate overlays after lock | Steady / 45 | Movement / 70 | Turn / 103 | Total / 218 |
| --- | ---: | ---: | ---: | ---: |
| `538dfdb` | 37 | 33 | 13 | 83 |
| M · `dcd648f` | 38 | 39 | 17 | 94 |
| N · Recovery changes | 40 | 44 | 22 | 106 |
| O · With panel and timing checks | 34 | 30 | 12 | 76 |
| P · Same build, separate run | 42 | 47 | 24 | 113 |

On O, Chrome skipped 101 visible frames before submission. Three visible replies arrived after 250 ms. A fourth, Tomato frame 20, arrived at 249.4 ms and never reached the display. Studio checks the age again after decoding. V2 withheld 34 visible overlays. Two drawings exceeded the error limit: Corn frame 11 (3.27/10.05 pixels) and BBQ frame 36 (29.72/29.18). Corn frame 30 had a center error of 2.84 pixels but too few visible probes for a footprint score. All three count as misses. No drawing changed a pixel outside the mask or appeared on a hidden target.

Of the 103 turn frames on O, Chrome skipped 60 and discarded two late replies. V2 withheld 27, misplaced one and lacked enough visible probes to score one. The remaining 12 were accurate. The largest decline from N came on BBQ: 14 accurate placements across all phases, down from 34. Chrome skipped 24 visible BBQ frames on O, up from eight on N.

On P, Chrome skipped 61 visible frames and discarded one late reply on Tomato frame 10. V2 withheld 43 visible placements. All displayed placements passed both error checks. Neither run painted a hidden target or spilled pixels outside the mask. The two runs used identical Studio code, recordings, initial selections and lock images. They show how much coverage can vary as processing time changes which frames reach the tracker.

Schedule N tested the two recovery changes before the additional checks for panel switches and capture stalls. Chrome showed 22 accurate turns: BBQ 12, Corn 3, orange juice 3, Pudding 3 and Tomato 1. Across all phases, Chrome showed just 8 accurate placements on Tomato’s 49 visible frames, skipping 32. Replaying N with the final checks reproduced every displayed pose and all 137 painted images.

### Which gains came from tracking?

On O, replaying the 329 submitted requests gave 79/122 accurate placements with Classic, 82 with `dcd648f` and 84 with this build. Only two responses changed between the V2 builds. The orange juice carton returned on frames 23 and 26, with center/footprint errors of 2.18/2.66 and 2.49/2.89 pixels. Chrome displayed them at ages of 176.3 and 67.9 ms.

Using only the requests Chrome actually displayed on O and counting every visible source frame after lock gives **71/218 for Classic, 74 for `dcd648f` and 76 for this build**. On N the same three engines scored 100, 102 and 106. All three lost coverage on O. The lower score on O reflects a different set of submitted and displayed frames. These runs cannot isolate how much of the timing difference came from the tracker.

The comparison against Classic flagged one lost placement on **Tomato frame 17**. Classic began recovering at frame 16 and placed the design at frame 17 with 0.49/4.26 pixels of error. Both V2 builds recovered frames 10 and 12, lost the print at 16, then waited for confirmation at 17. They matched Classic again at 20. Every Tomato pose, state and image on O matched between the V2 builds.

Replaying P’s 428 requests gave 116/162 for Classic and 118 for both V2 builds. The V2 builds produced identical poses and images, and both recovered Corn frames 25 and 26 over Classic. Restricting the comparison to the frames Chrome showed gave 111/218 for Classic and 113 for both V2 builds. The additional coverage from O to P cannot be credited to a tracking change.

Replaying all 353 requests from N with the same timestamps and JPEGs gave 105/146 accurate visible placements with Classic, 107/146 with `dcd648f` and 111/146 with current V2. Restricting the comparison to the requests Chrome actually showed and counting all 218 visible source frames after lock gave 100, 102 and 106 accurate placements respectively. **Four of the twelve additional placements from M to N came from better tracking on N.** The other eight are explained by the change in sampled frames when replaying `dcd648f`.

All four new placements came from the orange juice carton. The wider flow window recovered frame 23. Chrome next submitted frame 27, then 29 twice and 30. The previous V2 build `dcd648f` withheld all five responses. Current V2 withheld the next submission, frame 33. The table uses the last display of frame 29.

| Source frame | Center / footprint error | Age when displayed |
| --- | ---: | ---: |
| 23 | 2.10 / 2.59 px | 214.8 ms |
| 27 | 2.22 / 2.42 px | 111.8 ms |
| 29 | 2.41 / 2.66 px | 46.3 ms |
| 30 | 2.79 / 3.86 px | 148.4 ms |

The separate server replay of N took a median of 65.1 ms with `dcd648f` and 86.5 ms with current V2. One unchanged, accurate placement on Tomato frame 25 took 255.0 ms in this replay. Counting it as a miss leaves 110/146. An earlier run with the same poses and images missed the deadline on BBQ frame 35 instead (271.6 ms).

### Earlier Chrome runs

On M, `dcd648f` skipped 74 visible frames, discarded three expired replies and withheld 46 overlays. BBQ frame 35 passed the center limit at 8.29 pixels but missed the footprint limit at 12.37. Classic produced the same pixels on that request. The earlier `538dfdb` run skipped 94 frames, discarded two expired replies and withheld 39 overlays, with no misplaced overlay.

Replaying all 401 requests from M produced 94/149 accurate visible placements with Classic and 100/149 with `dcd648f`. Restricting replay to the requests Chrome displayed gave 92/145 and 98/145. The six gains came from Corn frames 25–26 and Tomato frames 10, 12, 14 and 18. These counts include resubmissions of frame zero and use the last response per source frame. Classic replay followed V2’s schedule. An independently timed Classic browser session could submit different frames.

V2 `538dfdb` reproduced all 401 images, tracking states and methods of `dcd648f` on M. The rise from 83 to 94 accurate frames across those two real-time runs therefore shows a difference in which frames reached the screen. The recovery introduced in `dcd648f` helped only in the fixed-clock comparison.

For comparison, the `538dfdb` run submitted 319 requests. On that schedule Classic scored 85/129 and `538dfdb` scored 88/129. Filtering to displayed requests gave 82/124 and 85/124, with gains on Corn frames 25–27. Replaying those same 319 requests with `dcd648f` and current V2 produced identical images and poses, scoring 88/129 for both.

### All matched requests

Across A–P, the two shifted selections and the earlier 319-request schedule, the comparison with `dcd648f` covered 6,225 requests. The tracker changed 13 responses. Every change recovered a previously withheld placement within the server’s 250 ms budget. Frame 29 appeared twice on N, so the 13 replies added **12 scored placements across eight distinct source frames**. Seven were from one carton turn and one was from the Corn can.

After counting only the last response per source frame on each schedule, accuracy rose from 1,710 to 1,722 out of 2,431 visible placements. Four gains were during movement and eight during turns. Withheld placements fell from 713 to 701. The same seven placements exceeded the error limit and one had too few probes. Neither build painted on a hidden target, spilled pixels or rendered a predicted pose. Counting late server responses as misses gave 1,704 and 1,712 accurate placements respectively. These totals reuse the five recordings and cannot establish performance on new objects.

### Age of displayed frames

| Real-time Chrome, after setup | `538dfdb` | M · `dcd648f` | N · Recovery | O · Current V2 | P · Current V2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Replies shown, including frames without paint | 310/314 | 393/396 | 343/348 | 318/324 | 422/423 |
| Replies shown with paint, including duplicates | 98 | 133 | 137 | 105 | 163 |
| Median displayed age | 121.8 ms | 99.4 ms | 106.7 ms | 108.9 ms | 92.8 ms |
| 95th percentile age | 202.4 ms | 176.9 ms | 203.2 ms | 203.5 ms | 161.4 ms |
| Maximum displayed age | 237.6 ms | 240.6 ms | 246.4 ms | 248.3 ms | 233.9 ms |
| Refreshes showing `STALE` | 257/1,800 | 111/1,798 | 264/1,799 | 309/1,799 | 90/1,800 |

N showed more accurate placements but also more stale refreshes than M. Corn accounted for 103 stale refreshes and Tomato for 95, up from 21 and 67. All five expired replies came from those two recordings. Three were on visible frames and two on hidden frames. All five were `LOST`. A single late request can leave the display stale for several refreshes. Median age for replies with an overlay rose from 55.5 to 64.4 ms. Browser scheduling and system load vary across runs.

Tomato accounted for 158 stale refreshes on O and 52 on P. Median age for replies with an overlay was 73.3 ms on O and 52.1 ms on P. All five stopped streams in each run ended in `STALE` with saving disabled. Separate browser tests passed 105 checks across seven scenarios covering delayed replies, delayed image decoding, pause, a stopped stream, engine switching and the pose-only preview.

## Interruption checks

An abrupt cut from orange juice frame 21 to another printed face exposed six wrong-panel renders in 129 trials with `dcd648f`. Four came from new descriptor matches and two from ordinary optical flow. Current V2 rendered none of the 129. Extending the test to cuts after the recovered frames gave **0 renders in 547 trials** across 70 distinct hidden images, including the first 129 trials. Each trial starts from a copy of the same tracking state for its cut point. These are deliberately constructed jumps, separate from chronological playback.

On three schedules, a 251 ms gap before frame 23 previously let a 35-point match rotate the carton by about 94° despite failing the original print check. Current V2 withheld all three. At the recorded intervals it recovered frame 23 with 28 measured points. Full tracking masks and simulated conflicts with another face also blocked the recoveries. Similar panels moving within a continuous scene can still be difficult to distinguish.

In 27 controlled sequences, the tracker saw black frames, an unrelated object or the wrong side of the product, then saw the selected print again. V2 left all 264 negative frames clear. It painted on 120 of 147 return frames and recovered at least once in every sequence. In a separate test, switching from the orange juice label to a similar panel on the carton produced no render in 120 single-frame trials.

Another 15 sequences interrupted the tracker immediately after four cylinder repairs and one flat-surface repair. Three more interrupted it after the fresh match to the original Tomato photo at frame 16. Each interruption lasted six frames. V2 kept all 108 interruption frames clear. In all 18 sequences it withheld the first frame after the original print returned and painted on the next five. These checks measure whether the overlay disappeared and came back. The placement accuracy tables above use separate annotated measurements.

Nine more sequences interrupted the orange juice turn after frame 26, 27 or 29 with a blackout, a different product or the opposite side of the carton. All 54 interruption frames stayed clear. In every sequence V2 withheld the first genuine return and painted the following five frames.

To check the new retries directly, 15 sequences interrupted Corn after frames 25 or 27 on L and orange juice after frames 21, 23 or 25 on M. The 90 interruption frames matched the incoming images pixel for pixel. V2 withheld the first return in every sequence and painted the next five, for 75 of 90 return frames.

The Corn recording also tests sensitivity to frame order and spacing. Replaying the first 38 requests of schedule K gave Classic 22/26 accurate visible placements and V2 24/26. Removing duplicate source frames gave 22/26 and 23/26. Keeping only even or odd requests gave both engines 14/16 or 13/17 respectively. These checks reuse the same inputs and do not count toward the main scores.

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

## What changed

Studio uses `tracking_engine: "v2"` by default for `live_camera: true`. Send `"classic"` for the previous behavior. Photo requests reject explicit V2. The Python factories `InstantSurfaceTarget.from_snapshot` and `LiveARSession.from_instant_target` still default to Classic. V2 requires synchronous updates. Both camera engines suppress unmeasured poses.

* The tracker can retain up to six views with descriptors tied to the selected surface. Learning requires consecutive timed measurements, sufficient support and a check against the original photograph. Suspect measurements and explicit tracking masks prevent learning. A stored view supplies matches for a new pose solve only when the original bank has no solution. The gallery stays in memory until reset or a new selection.
* Studio's foreground mask controls rendering. A hand covering part of the print can still contribute keypoints inside the selection, so a recovered view must also match the original print. Keep the label clear while showing the tracker new angles.
* For flat surfaces, V2 checks for a sudden jump when fewer than one third of the previous points support the pose. If detail away from those points contradicts the jump, the tracker can match the previous frame’s print again. This `planar_chain` repair needs at least twice as many inliers, lower reprojection error, a plausible step and agreement with the surrounding image. The two views must overlap, and another visible panel can veto the change. The repair counts toward the limit of three consecutive frame-to-frame matches and cannot teach the gallery.
* A turn can leave too few points to follow a flat face. If a plausible match to the preceding frame fails the print detail check, V2 can pick new corners on the last verified face and track them forward and back (`planar_flow`). Both fits need at least 24 distinct points. They must agree on the center within two input pixels and explain at least 80% of each other’s points within 2.5 pixels. V2 repeats the print detail check on the new fit and still requires overlap and identity checks. The repair uses the same three-match limit and cannot teach the gallery.
* For cylinders, V2 can retry a sharp drop in support with an 11 × 11 optical-flow window (`narrow_flow`). A second search tries several rotations and vertical scales (`surface_flow`). A local affine fit can refine the two strongest proposals to account for shear. Reflections, extreme stretching and fits supported by fewer than 24 points are rejected.
* A proposed image transform only tells the tracker where to look. It must measure the tracks again in both directions, solve the pose, and verify the original print. Replacing an existing fit requires more support and at least two thirds of the prior inliers. Immediately after a descriptor relock, transformed flow cannot replace an existing fit. A flow repair never renews the descriptor lifetime.
* At a steep angle the broad artwork check is unreliable. A transformed search cannot displace an ordinary fit with at least 24 inliers there, except when the previous repair already requires print verification and the ordinary fit fails it. After a steep-angle repair, the tracker checks the center of the original print on every flow update until it gets a fresh lock. This helps detect points sliding together around the rim. It can also hide the design when a hand covers the center, even if the edges remain visible.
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

| Fixed clock, 20 Hz | Classic | Previous V2 (`538dfdb`) | Current V2 |
| --- | ---: | ---: | ---: |
| Steady | 45/45 | 45/45 | 45/45 |
| Movement | 58/70 | 65/70 | 65/70 |
| Turn | 23/103 | 23/103 | 26/103 |
| All visible | 126/218 | 133/218 | 136/218 |

Seven gains came from one movement of the Tomato can. Classic withheld frames 10–16. V2 recovered at frame 10, matched the original photo again at frame 16 and stayed within the placement limit through frame 28. This raised the Tomato score from 21/49 to 28/49.

The current update recovered orange juice frames 27–29, taking the carton from 26/33 to 29/33. The center and mean footprint errors were 3.35/4.49, 1.34/3.25 and 0.34/3.55 pixels respectively. The previous V2 withheld all three. These were consecutive frames from one turn. The other scores stayed at Corn 24/45, Pudding 21/44 and BBQ 34/47.

Across all five clips, Classic withheld 90 visible frames, previous V2 withheld 83 and current V2 withheld 80. All three misplaced BBQ frames 35 and 36, where the mean footprint errors were 10.47 and 12.79 pixels. All left the 377 hidden frames clear and produced zero spill pixels. V2 retained every accurate placement from both earlier versions.

In 46 of the 103 turn frames, the center was visible but fewer than seven footprint samples were visible. Both engines withheld the overlay in all 46 cases. These frames stay in the denominator as misses. On the other 57 turns, V2 made 26 accurate placements, withheld 29 and misplaced two.

The optional timing report covered 595 session steps per engine. Classic took a median of 83.6 ms and a 95th percentile of 179.1 ms. Current V2 took 81.7 ms and 192.3 ms respectively. Three Classic steps and five V2 steps exceeded 250 ms before any browser overhead. Neither sustained the simulated 50 ms frame interval.

| Historical schedules A–K | Classic accurate | V2 accurate |
| --- | ---: | ---: |
| Steady | 423/423 | 423/423 |
| Movement | 378/450 | 383/450 |
| Turn | 189/552 | 199/552 |
| All visible | 990/1,425 | 1,005/1,425 |

The 15 additional accurate placements came from seven distinct frames: Corn 25–28 and Tomato 10, 14 and 17. Classic withheld 430 visible overlays and misplaced five. V2 withheld 417 and misplaced three. Turning was still the hardest part: V2 missed 353 of 552 visible placements during turns.

Ten gains came from Corn and five from Tomato. On the final response for each gain, seven used `surface_flow`, five used `narrow_flow`, two used ordinary tracking and one used descriptor reacquisition. No response in A–K used `learned_view`. The synthetic tests demonstrate that fallback separately.

The two shifted selections scored 101/155 for Classic and 111/155 for V2. All ten gains came from the Corn recording. Across the 3,653 original and 368 shifted requests, neither engine painted on a hidden target or spilled pixels outside the visible mask. V2 retained every placement that passed the Classic threshold. Among the 990 accurate Classic placements in A–K, footprint error increased on 55 and decreased on 30. The mean rose from 2.65 to 2.68 pixels.

### Server processing time

These times include decoding the request and encoding the response. The replay used the same 3,653 A–K requests in each run. All rendered RGB images and poses matched between previous and current V2, including duplicates. The three newly recovered carton frames came from the separate fixed-clock test.

| A–K server time | Classic | Previous V2 | Current V2 |
| --- | ---: | ---: | ---: |
| Median | 86.6 ms | 92.0 ms | 79.7 ms |
| 95th percentile | 192.6 ms | 198.5 ms | 173.7 ms |
| Replies over 250 ms | 41 | 53 | 22 |
| Of those, replies containing an overlay | 9 | 9 | 2 |

Counting accurate final responses that took over 250 ms as misses leaves 996/1,425 accurate placements for previous V2 and 1,003/1,425 for current V2. These are upper bounds for the same request schedule. Capture, transfer and display also consume part of that time.

Most processing time went to searches while the target was lost. The 2,356 `LOST` replies consumed 284.5 of 347.8 seconds with previous V2 and 245.0 of 298.8 seconds with current V2. In 96 of those requests, current V2 spent under 4 ms on tracking. Median server time for that subset fell from 111.9 to 4.5 ms. The other requests also ran faster overall. Load varies across runs, so the full difference cannot be attributed to skipping searches.

A separate profile of schedule K counted 11 deferred searches in 366 requests. Those 11 replies took a median of 83.5 ms with previous V2 and 4.1 ms with current V2. All 11 returned the same unpainted image. The other requests took longer in this profile, leaving the total almost unchanged at 29.6 versus 29.7 seconds. Most frames still required a full search.

### What changed on individual frames

On schedule K, Classic placed the Corn label 10.26 pixels from the annotated center on frame 25 and 27.45 pixels away on frame 28. V2 brought those errors down to 2.85 and 3.89 pixels, with mean footprint errors of 4.16 and 5.72 pixels. On the next submitted frame, the print no longer confirmed the pose and Studio withheld the overlay.

In a discarded experiment, relying on flow support alone after a repair led to 204 pixels of spill across responses on schedule F. With the continuing print check, V2 recovered Corn frames 25–27 with no spill and stopped painting at frame 28. The two schedules use different intervening frames and timestamps. A successful repair on one schedule can still fail on another.

On schedule J, both engines placed the BBQ design center within 2.25 pixels on frame 34, but the footprint error was 10.61 pixels. This counts as an inaccurate placement.

An additional schedule, L, captured 374 requests in Chrome. Replaying those requests produced 96/143 accurate visible placements with Classic and 99/143 with V2. On orange juice frames 19 and 20, center errors fell from 24.17 and 24.54 pixels to 1.92 and 1.81. V2’s footprint errors were 2.41 and 2.36 pixels. On frame 19, the tracker had dropped from 58 points to 12 before finding 38 matches against the previous frame. This comparison uses the server responses for the same requests; L is separate from A–K.

Schedule L also showed a slowdown. The 95th percentile rose from 183.4 ms with previous V2 to 223.0 ms with current V2. Two accurate responses exceeded the deadline on the server alone: BBQ frame 35 (275.8 ms) and orange juice frame 19 (266.7 ms). Counting those as misses leaves 97/143, compared with 99/143 for previous V2. The poses and rendered images matched previous V2 on all 374 requests.

An isolated repeat of L reproduced every pose and image. Its 95th percentile was 173.3 ms, and orange juice frame 19 took 182.5 ms. All 99 accurate placements finished within the server budget. The one late overlay was on Tomato frame 10, which already exceeded the placement error limit. The timing difference between these runs shows why a single replay cannot establish a consistent speedup.

## What Chrome actually displayed

Chrome fed the five recordings into Studio in real time, with the foreground mask on and V2 selected. No physical camera was accessed. The source advanced at 20 frames per second for six seconds per recording. Studio could skip frames while waiting for a response. Both runs used the same source recordings and lock images. Their request schedules differed, so the change in coverage includes differences in which frames the browser submitted.

| Visible frames after lock | Previous V2 accurate | Current V2 accurate | Skipped | Expired | Withheld | Misplaced |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Steady (45) | 37 | 38 | 7 | 0 | 0 | 0 |
| Movement (70) | 33 | 39 | 23 | 0 | 8 | 0 |
| Turn (103) | 13 | 17 | 44 | 3 | 38 | 1 |
| Total (218) | 83 | 94 | 74 | 3 | 46 | 1 |

The last four columns describe the current run. Previous V2 skipped 94 frames, discarded two expired replies and withheld 39 overlays, with no misplaced overlay. In the current run, BBQ frame 35 passed the center limit at 8.29 pixels but missed the footprint limit at 12.37. Classic produced the same pixels on that request. Neither run showed hidden-target paint or mask spill. Chrome submitted orange juice frames 27–29 after the tracker had already lost the face. All three stayed `LOST` despite their success in fixed-clock replay.

The change during turns varied by object. Accurate turn frames rose from 5 to 11 for BBQ and from 2 to 3 for Pudding. Corn fell from 4 to 3, and both orange juice and Tomato fell from 1 to 0. Faster replies helped Studio sample more of the motion, but tracking still broke during rotation.

Replaying all 401 requests from the current run produced 94/149 accurate visible placements with Classic and 100/149 with V2. Restricting replay to the requests Chrome displayed gave 92/145 and 98/145. The six gains came from Corn frames 25–26 and Tomato frames 10, 12, 14 and 18. These counts include resubmissions of frame zero and use the last response per source frame. Classic replay followed V2’s schedule. An independently timed Classic browser session could submit different frames.

Previous V2 reproduced all 401 current V2 images, tracking states and methods on that same schedule. The rise from 83 to 94 accurate frames across the two real-time runs therefore shows a difference in which frames reached the screen. The new turn recovery helped only in the fixed-clock comparison.

For comparison, the previous run submitted 319 requests. On that schedule Classic scored 85/129 and previous V2 scored 88/129. Filtering to displayed requests gave 82/124 and 85/124, with gains on Corn frames 25–27.

| Real-time Chrome, after setup | Previous V2 | Current V2 |
| --- | ---: | ---: |
| Replies shown, including frames without paint | 310/314 | 393/396 |
| Replies shown with paint, including duplicates | 98 | 133 |
| Median displayed age | 121.8 ms | 99.4 ms |
| 95th percentile age | 202.4 ms | 176.9 ms |
| Maximum displayed age | 237.6 ms | 240.6 ms |
| Refreshes showing `STALE` | 257/1,800 | 111/1,798 |

Median time before the request fell from 42.1 to 27.5 ms on displayed frames. For replies with an overlay, median age at display fell from 74.3 to 55.5 ms. A separate two-clip encoding probe measured 12.35 ms with asynchronous encoding and 5.95 ms with immediate encoding. That shorter probe also had more stale refreshes with immediate encoding (245/720 versus 152/719). Browser scheduling and system load vary, and these runs cannot isolate the effect of encoding on total coverage.

All five stopped streams ended in `STALE` with saving disabled. Separate browser tests passed 105 checks across seven scenarios covering delayed replies, delayed image decoding, pause, a stopped stream, engine switching and the pose-only preview.

## Interruption checks

In 27 controlled sequences, the tracker saw black frames, an unrelated object or the wrong side of the product, then saw the selected print again. V2 left all 264 negative frames clear. It painted on 120 of 147 return frames and recovered at least once in every sequence. In a separate test, switching from the orange juice label to a similar panel on the carton produced no render in 120 single-frame trials.

Another 15 sequences interrupted the tracker immediately after four cylinder repairs and one flat-surface repair. Three more interrupted it after the fresh match to the original Tomato photo at frame 16. Each interruption lasted six frames. V2 kept all 108 interruption frames clear. In all 18 sequences it withheld the first frame after the original print returned and painted on the next five. These checks measure whether the overlay disappeared and came back. The placement accuracy tables above use separate annotated measurements.

Nine more sequences interrupted the orange juice turn after frame 26, 27 or 29 with a blackout, a different product or the opposite side of the carton. All 54 interruption frames stayed clear. In every sequence V2 withheld the first genuine return and painted the following five frames.

The Corn recording also tests sensitivity to frame order and spacing. Replaying the first 38 requests of schedule K gave Classic 22/26 accurate visible placements and V2 24/26. Removing duplicate source frames gave 22/26 and 23/26. Keeping only even or odd requests gave both engines 14/16 or 13/17 respectively. These checks reuse the same inputs and do not count toward the main scores.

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
* For cylinders, V2 can retry a sharp drop in support with an 11 × 11 optical-flow window (`narrow_flow`). A second search tries several rotations and vertical scales (`surface_flow`). A local affine fit can refine the two strongest proposals to account for shear. Reflections, extreme stretching and fits supported by fewer than 24 points are rejected.
* A proposed image transform only tells the tracker where to look. It must measure the tracks again in both directions, solve the pose, and verify the original print. Replacing an existing fit requires more support and at least two thirds of the prior inliers. Immediately after a descriptor relock, transformed flow cannot replace an existing fit. A flow repair never renews the descriptor lifetime.
* At a steep angle the broad artwork check is unreliable. A transformed search cannot displace an ordinary fit with at least 24 inliers there, except when the previous repair already requires print verification and the ordinary fit fails it. After a steep-angle repair, the tracker checks the center of the original print on every flow update until it gets a fresh lock. This helps detect points sliding together around the rim. It can also hide the design when a hand covers the center, even if the edges remain visible.
* While that print is still clear, V2 can replace the repaired tracks with a new match against the original photo. It starts checking after six frames without a descriptor refresh, then every third frame while the flow remains stable. The fresh pose must be unambiguous, have at least 16 distinct matching pixels and agree with the measured position, depth, orientation and print. A failed search leaves the existing checks in force. The extra search can increase response time.
* Both the composite and pose-only paths report `tracking_engine`, `tracking_method`, `tracking_inliers` and `tracking_views`. These fields describe the measurement. Foreground occlusion can still hide the artwork.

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
.\.venv\Scripts\python.exe scripts\bench_camera_v2.py --output camera-results.json
```

Use `--cache PATH` if the cache is outside `.cache/hd-showcase`. The five directories are `hope-obj02-bbq`, `hope-obj07-corn`, `hope-obj17-oj`, `hope-obj05-pudding` and `hope-obj26-tomato`. Each needs its manifest, RGB frames, visible masks, PLY mesh with UV coordinates and scoring annotations. A separate CAD texture is optional for this check. The ZIP includes the comparison script. It does not download the recordings.

The script decodes each 480 × 360 JPEG once for both engines. It locks on frame zero, scores the next 119 frames per clip, and advances timestamps by 50 ms with no drops. The JSON includes the selection, camera matrix, input hashes, probe counts and per-frame measurements. The 20 Hz clock is simulated. This test measures coverage on the recordings, independently of the computer's ability to present frames on time.

## How recorded frames were scored

The development set contains five recordings: BBQ, Corn, orange juice, Pudding and Tomato. A through K are historical request schedules over those recordings. Two extra runs shift the selection box two pixels right and two pixels up. Repeated schedules and selection changes stress the same scenes. They do not increase the number of independent recordings. The fixed-clock script above uses every frame, so its totals differ from the historical replay.

The phase names refer to fixed source frame ranges in the recording driver: **steady** 0–9, **movement** 10–23 and **turn** 24–119. They are approximate descriptions of the action. Historical schedules can include a new submission of frame zero after the lock. The fixed-clock benchmark always starts scoring at frame one.

Each comparison fixes the lock image, submitted image bytes, frame order, timestamps, intrinsics, selection and mask settings. The tracker gets the one-photo registration and incoming frames. The scorer uses the annotated mesh, poses and visible mask only after tracking. Raw recordings, annotations and browser logs stay outside the distribution.

An accurate placement requires a painted overlay, a visible center and at least seven visible probes out of nine. Both the center error and the mean error across visible probes must be at most 10 pixels at 720p equivalent. A withheld visible frame counts as a miss. A center-only result with too few visible probes gets no full-placement credit. Each source frame contributes its last response per schedule to accuracy. Every response, including duplicates, is checked for hidden-target paint and mask spill. Spill counts pixels outside the visible object mask that changed by more than 10 levels in any RGB channel.

## Results on the development recordings

The following counts measure tracking and rendering before the browser checks the age of the response. Every visible frame with a missing or inaccurate overlay counts against the score. The two comparisons sample the same recordings differently. Keep their totals separate.

| Fixed clock, 20 Hz | Classic accurate | V2 accurate |
| --- | ---: | ---: |
| Steady | 45/45 | 45/45 |
| Movement | 58/70 | 65/70 |
| Turn | 23/103 | 23/103 |
| All visible | 126/218 | 133/218 |

The improvement came from one continuous movement of the Tomato can. Classic withheld frames 10–16. V2 recovered at frame 10, matched the original photo again at frame 16 and stayed within the placement limit through frame 28. This raised the Tomato score from 21/49 to 28/49. The other scores were unchanged: Corn 24/45, Pudding 21/44, orange juice 26/33 and BBQ 34/47.

Across all five clips, Classic withheld 90 visible frames and V2 withheld 83. Both engines misplaced BBQ frames 35 and 36, where the mean footprint errors were 10.47 and 12.79 pixels. Both left all 377 hidden frames clear and produced zero spill pixels. V2 retained every accurate Classic placement.

In 46 of the 103 turn frames, the center was visible but fewer than seven footprint samples were visible. Both engines withheld the overlay in all 46 cases. These frames stay in the denominator as misses. On the other 57 turns, V2 made 23 accurate placements, withheld 32 and misplaced two.

| Historical schedules A–K | Classic accurate | V2 accurate |
| --- | ---: | ---: |
| Steady | 423/423 | 423/423 |
| Movement | 378/450 | 383/450 |
| Turn | 189/552 | 199/552 |
| All visible | 990/1,425 | 1,005/1,425 |

The 15 additional accurate placements came from seven distinct frames: Corn 25–28 and Tomato 10, 14 and 17. Classic withheld 430 visible overlays and misplaced five. V2 withheld 417 and misplaced three. Turning was still the hardest part: V2 missed 353 of 552 visible placements during turns.

Ten gains came from Corn and five from Tomato. On the final response for each gain, seven used `surface_flow`, five used `narrow_flow`, two used ordinary tracking and one used descriptor reacquisition. No response in A–K used `learned_view`. The synthetic tests demonstrate that fallback separately.

The two shifted selections scored 101/155 for Classic and 111/155 for V2. All ten gains came from the Corn recording. Across the 3,653 original and 368 shifted requests, neither engine painted on a hidden target or spilled pixels outside the visible mask. V2 retained every placement that passed the Classic threshold. Among the 990 accurate Classic placements in A–K, footprint error increased on 55 and decreased on 30. The mean rose from 2.65 to 2.68 pixels.

In these A–K runs, median server time rose from 86.6 ms to 92.0 ms and the 95th percentile from 192.6 ms to 198.5 ms. Classic took over 250 ms on 41 requests and V2 on 53. Each engine produced nine late replies containing an overlay. All nine late V2 overlays matched Classic pixel for pixel. The browser measures the 250 ms limit from video frame presentation, so encoding, transfer and decoding also count. Replay timings vary with machine load.

### What changed on individual frames

On schedule K, Classic placed the Corn label 10.26 pixels from the annotated center on frame 25 and 27.45 pixels away on frame 28. V2 brought those errors down to 2.85 and 3.89 pixels, with mean footprint errors of 4.16 and 5.72 pixels. On the next submitted frame, the print no longer confirmed the pose and Studio withheld the overlay.

In a discarded experiment, relying on flow support alone after a repair led to 204 pixels of spill across responses on schedule F. With the continuing print check, V2 recovered Corn frames 25–27 with no spill and stopped painting at frame 28. The two schedules use different intervening frames and timestamps. A successful repair on one schedule can still fail on another.

On schedule J, both engines placed the BBQ design center within 2.25 pixels on frame 34, but the footprint error was 10.61 pixels. This counts as an inaccurate placement.

An additional schedule, L, captured 374 requests in Chrome. Replaying those requests produced 96/143 accurate visible placements with Classic and 99/143 with V2. On orange juice frames 19 and 20, center errors fell from 24.17 and 24.54 pixels to 1.92 and 1.81. V2’s footprint errors were 2.41 and 2.36 pixels. On frame 19, the tracker had dropped from 58 points to 12 before finding 38 matches against the previous frame. This comparison uses the server responses for the same requests; L is separate from A–K.

## What Chrome actually displayed

A separate Chrome run fed the five recordings into Studio in real time, with the foreground mask on and V2 selected. This used a controlled video stream. No physical camera was accessed. The source advanced at 20 frames per second for six seconds per recording. Studio could skip frames while waiting for a response.

| Visible source frames after lock | Accurate overlay | No displayed frame | Displayed without overlay |
| --- | ---: | ---: | ---: |
| Steady (45) | 37 | 8 | 0 |
| Movement (70) | 33 | 32 | 5 |
| Turn (103) | 13 | 56 | 34 |
| Total (218) | 83 | 96 | 39 |

Of the 96 visible frames with no display, Studio skipped 94 before submission and two replies expired. The 83 accurate placements accounted for every visible overlay in this count. There was no hidden-target paint or spill. The Tomato movement illustrates the difference from fixed-clock replay: frame 10 expired, frames 16 and 20 showed `RECOVERING`, and Studio skipped the other 11 movement frames.

The same browser run gives two narrower comparisons. Both include resubmissions of frame zero and count the last response per source frame. Replaying all 319 submitted requests produced 85/129 accurate visible placements with Classic and 88/129 with V2. Restricting the replay to requests Chrome displayed gave 82/124 and 85/124. The three gains were Corn frames 25–27. Classic used the V2 request schedule in both comparisons. Running Classic in Chrome could produce a different schedule.

Chrome displayed 310 of 314 replies after setup, including replies with no overlay. Their median age was 121.8 ms, the 95th percentile was 202.4 ms and the oldest was 237.6 ms. The status read `STALE` on 257 of 1,800 screen refreshes. All five stopped streams ended in `STALE` with saving disabled. Separate browser tests passed 105 checks across seven scenarios covering delayed replies, delayed image decoding, pause, a stopped stream, engine switching and the pose-only preview.

## Interruption checks

In 27 controlled sequences, the tracker saw black frames, an unrelated object or the wrong side of the product, then saw the selected print again. V2 left all 264 negative frames clear. It painted on 120 of 147 return frames and recovered at least once in every sequence. In a separate test, switching from the orange juice label to a similar panel on the carton produced no render in 120 single-frame trials.

Another 15 sequences interrupted the tracker immediately after four cylinder repairs and one flat-surface repair. Three more interrupted it after the fresh match to the original Tomato photo at frame 16. Each interruption lasted six frames. V2 kept all 108 interruption frames clear. In all 18 sequences it withheld the first frame after the original print returned and painted on the next five. These checks measure whether the overlay disappeared and came back. The placement accuracy tables above use separate annotated measurements.

The Corn recording also tests sensitivity to frame order and spacing. Replaying the first 38 requests of schedule K gave Classic 22/26 accurate visible placements and V2 24/26. Removing duplicate source frames gave 22/26 and 23/26. Keeping only even or odd requests gave both engines 14/16 or 13/17 respectively. These checks reuse the same inputs and do not count toward the main scores.

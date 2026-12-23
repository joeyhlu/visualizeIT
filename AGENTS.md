# VisualizeIT: Studio V2 handoff

The goal is to keep artwork attached to the **selected print** as a person moves or turns a real object. The reported failure is that tracking works briefly, then goes `STALE` or `LOST`. Treat these as separate problems: `STALE` means the browser lacks a fresh result; `LOST` means the tracker could not verify a pose. A timely pose can also be wrong.

**Status at `7143fee` (December 2026):** the cylinder rotation repair is published on `origin/v2`. Matched replay improved. Real-time Chrome coverage remains poor, and sustained physical-camera tracking is unverified. Start with [next priorities](#next-priorities) and the [measurement history](docs/studio-v2.md) before repeating experiments.

## Next priorities

These are proposed investigations. Keep each change small enough to attribute its effect.

1. **Find where Chrome loses time.** Compare runs U and V with T, separating capture, JPEG encoding, transport, server work, decode and actual draw. Group skipped frames by the preceding request's state and cost. Profile failed searches first: feature extraction was the largest measured cost on T. Measure both accurate turns displayed and total accurate frames within the freshness limit. A faster replay alone cannot establish a browser improvement.
2. **Catch confident but wrong cylinder rotations.** Reproduce D's BBQ frame 23 jump and V's frame 30 misplacement from their entire prefixes. Both fall outside the latest repair. Test whether independent print or motion evidence distinguishes them from genuine fast turns. Include a real turn that must remain accepted, a blackout, a wrong face and an ambiguous match. Avoid broadening the angle or inlier rule on the strength of one bottle.
3. **Keep tracking through the next turn.** Check why T frame 29 often misses the deadline and why 34 remains withheld. Compare the support at 26 with S, where Chrome showed 27–34. Then revisit Corn 27 and orange juice 25/27–29, which passed at the fixed clock and missed on T. Measure recovery after returning to the original face.
4. **Validate on a physical camera with the user.** The user must initiate camera access. Check steady hold, translation, gradual and fast rotation, occlusion, return, a different face and a stalled stream. Record device, resolution, latency, coverage and visible failures. Until then, describe the evidence as recorded-camera or synthetic.

## Phone page

`bench/web/design-studio/phone*.js` is the phone version: everything runs in the browser. Try tracker changes on the whole page with recorded walk-arounds as the camera, one run at a time, since parallel runs slow tracking and change the result. Files a phone needs go in `PHONE_STATIC` with relative URLs, so that `tools/build_phone_site.py` can host them. See [docs/phone-camera.md](docs/phone-camera.md).

## Recorded video

`scripts/map_video.py` and `bench/video_map.py` map a recorded walk-around without the live tracker: full-frame optical flow, a COLMAP camera solve, a plane, cylinder or free-form surface on the selected object, then a rendered design. `run_live_tracker.py --output` is the older path. `bench/video_studio.py` puts this behind an upload page (`bench/web/video/`) that the desktop Studio and the phone server share through `VideoStudio.handle`. When changing the surface fit, look at rendered frames as well as scores: a design at the wrong depth can still move smoothly. Fit only points seen near the selected frame, because later views add points behind the object. Never smooth the camera poses: averaging them drags the design behind a shaking camera. `SurfaceLock` corrects drift against the object's own print instead. After a click, `bench/object_shape.py` measures thousands of depths from several views, because the camera solve leaves too few points on plain things such as a leather camera. Bottles and cups are measured by `bench/outline_shape.py` from their outline in about ten pictures around the walk, because clear glass, metal and plain plastic have nothing else to go by; a `cylinder` can therefore have a `profile` of radii. When the object rarely matches its own print, `SurfaceLock` drops its corrections: on shiny things they follow reflections. Quick turns: solve the scene from calm, sharp keyframes only, then place blurred frames against it (`_fill_in`). `_bridge` joins stretches filmed from different sides; it must use every spot once, or rows of identical shelf holes join unrelated footage. Judge results in close-up strips, not small full frames. Tests: `python -m unittest bench.test_video_map bench.test_pick_object bench.test_object_shape bench.test_outline_shape bench.test_video_studio`.

Speed: time changes back to back with the previous commit on the same idle machine, since timings drift. Lighter camera solver settings can look fine on calm clips and then need slow retries on shaky ones, so check a very shaky clip and one with a gap too.

`bench/shading.py` lights the design in recorded videos. The object's print never changes, so it compares each frame with the clip's typical picture, in linear light, and treats the difference as light. Glare is added only where the fine print loses contrast, and blur only where the frame itself is blurred; loosening either check causes false white patches or smearing. Colour comes from a vote among bright pixels on the object, near it and across the scene, limited to colours lamps and daylight can have. Judge colour changes with a white, black and coloured test card as well as a design. Studio live does not use it. Tests: `python -m unittest bench.test_shading`.

## Click and hand control

`bench/pick_object.py` turns a click into an outline, a flat or round shape and squared-up edges. `bench/hand_control.py` finds hands and turns pinches into placement. Both run MediaPipe models through OpenCV, so neither needs the `mediapipe` package. Studio serves them at `/api/pick` and `/api/hands`. The hand models run in a separate one-core process: running them inside the server took processor time from live tracking and caused `LOST`. Compare live tracking with Hand control on and off after changing it. Tests: `python -m unittest bench.test_hand_control`.

## Generated designs

`bench/design_ai.py` draws designs with OpenAI; `bench/design_generator.py` holds the free built-in shapes. Every call costs the owner money, so never call it without being asked, and keep saving each picture before using it. Drawing runs outside the graphics thread, or live tracking would freeze. Never remove the background of a label, cover or pattern: their plain edges belong to the design. OpenAI retires models (`gpt-image-1` stopped working in October 2026), so check `MODEL` first if drawing fails. The phone page reaches it through `tools/phone_designs.py` and `bench/web/design-studio/phone-ai.js`: the key never leaves the computer, every route checks the QR code's key, and drawings are polled because a phone or tunnel drops long requests. Tests use stand-in replies: `python -m unittest bench.test_design_ai tools.test_phone_designs`.

## What shipped

| Reference | Progress |
| --- | --- |
| `studio-60` · `7c5287e` | Classic checkpoint. Keep it available for comparisons. Work on `v2` for Studio V2 changes; leave `main` and `studio-60` alone unless requested. |
| `6b09831` through `541de6a` | Live engine selection, verified views, measured recovery, freshness clearing, camera benchmarks, planar and cylinder safeguards. |
| `c1d2db2`, `4e3e5b2` | Bounded repeated searches, full-resolution cylinder retries, two-flow confirmation and ordered parallel pose checks. Fixed-clock Corn 25–27 recovered. |
| `ec2f02a` | Recovered orange juice 22/25/26 on R. An extra print check prevented all five previously observed wrong-face renders in 256 deliberate cuts. Baseline for the BBQ fix. |
| `7143fee` | Rechecked weak ORB jumps after a capture gap. Added four regression tests. Recovered T 29/31, J 34/35 and earlier 31/34 on BBQ: six placements across four distinct frames. |

Check `git status --short --branch` and the actual branch heads before working. The table identifies tested builds. Update this handoff after a verified milestone: record the tested revision, what changed, before/after evidence, regressions, open questions and the next useful experiment. Keep detailed run history in [docs/studio-v2.md](docs/studio-v2.md).

## Where to work

Start with [Windows setup and usage](README.md#run-visualizeit-ar-studio-locally) and [the frame pipeline](docs/studio-v2.md#how-a-camera-frame-moves-through-studio). The Studio implementation is under `bench/`. Ignore any empty `studio_server.py` or `studio_ui.html` at the repository root.

| Path | Responsibility |
| --- | --- |
| [bench/studio_ui.html](bench/studio_ui.html) | Capture timestamps, one camera request in flight, display, expiry, editing and saving. |
| [bench/studio_server.py](bench/studio_server.py) | One shared workspace, one lock and one graphics worker. Validates inputs, selects the engine and owns session, placement, snapshots and exports. |
| [bench/live_pipeline.py](bench/live_pipeline.py) | Session, pose policy, occlusion and compositing. Preserve prepared CAD playback, pause/scrub and still-image editing. |
| [bench/instant_target.py](bench/instant_target.py), [bench/camera_tracking.py](bench/camera_tracking.py) | One-photo registration, planar recovery, verified camera views, cylinder support and identity checks. Start at `_flow_retry_eligible`, `_guard_cylinder_support` and `_verify_cylinder_anchor`. |
| [bench/fast_tracker.py](bench/fast_tracker.py), [bench/relocalizer.py](bench/relocalizer.py), [bench/motion_model.py](bench/motion_model.py) | Cylinder flow and ORB fits, descriptor search, pose arbitration, reseeding and motion history. Follow `PredictiveRigidTracker.update` into `HybridRelocalizingTracker` arbitration. |
| [bench/test_instant_target.py](bench/test_instant_target.py) | `TestFlowRetryOptIn` and `TestCameraViews` cover recovery, exclusion boundaries and view learning. |

The [offline pipeline](bench/OFFLINE_PIPELINE.md), [initialized prototype](docs/prototype.md), [native iOS app](native-ios/README.md), Unity scaffold and [reconstruction specification](server/README.md) are separate efforts. Studio results do not validate phone builds or a deployed service.

## Behavior to preserve

- Studio defaults new live locks to V2. Classic remains selectable for the next lock. Photos reject explicit V2. `InstantSurfaceTarget.from_snapshot` and `LiveARSession.from_instant_target` default to Classic. V2 updates are synchronous.
- Both live engines require a measured pose. Prediction may guide a search; never render a coasted pose. A `RECOVERING` candidate needs confirmation. Clear expired overlays, feedback and live saving at **250 ms** from video presentation, including encoding and display. A late reply must not revive an expired frame.
- Keep up to six independently confirmed RootSIFT views in memory for the current lock. Clear them on reset or a new selection. Use learned views only when the original bank has no solution. Preserve descriptor age, the priority of ordinary fits, independent print confirmation, geometry, mask, identity and competing-panel vetoes.
- Preserve the three-match planar continuation limit, cylinder flow agreement and native-resolution retry checks. Evaluate parallel pose candidates in original order. After repeated timed losses, deferred searches still advance the clock and return `LOST`; search again by the third submission or 180 ms, whichever comes first. See [recovery rules](docs/studio-v2.md#what-changed).
- Keep foreground compositing separate from tracking exclusion masks. Verify both the composited and pose-only paths. Preserve pinned snapshots, reset, placement edits, PNG/PLY/OBJ export and the original ground truth.

## Why the BBQ repair is narrow

On T, all 45 withheld turns reported `LOST`. Of 42 skipped turns, 36 followed `LOST` and six followed `TRACKING`. The 45 distinct losses associated with misses consumed 3,198.8 ms in profiling: 1,542.5 ms extracting RootSIFT features, 620.0 ms matching and 567.5 ms solving. These associations do not prove the cause of every skip.

The loss after frame 26 began at **frame 19**. A 197.2 ms gap expired optical flow (default grace 5/30 s). A 19-inlier ORB fit with only 0.84 px median residual jumped 64.16° while the annotated change was 15.9°. For an adjacent, timed, unmasked, verified V2 cylinder update immediately after an external descriptor seed, the fast tracker now challenges a 16–23 inlier fit turning over 50° after grace expires but within 250 ms. It retains the old rotation locally only for that comparison. `orb_rotation_unverified` lets the hybrid tracker search the current image. Ambiguity or blackout must leave it clear.

On the same T requests, the new search found 35 inliers at 19. Orientation error at 26 fell from **59.9° to 14.3°**. Flow recovered 29 and 31 with 13 inliers each, but orientation was still about 25° off and the central print check did not independently confirm them. The wider transformed-template experiments produced up to 40 inliers without print agreement. Do not install those fits based on count alone. See [the diagnosis](docs/studio-v2.md#why-bbq-tracking-failed-after-frame-26-on-t).

Remaining counterexamples: D accepted a 62.3° jump with 34 inliers after 100.3 ms. At 33, orientation was **120.8° off** despite passing both pixel checks. On V, BBQ 30 followed a 160.3 ms gap and displayed at 240.3 ms with 13.35/15.51 px center/footprint errors. Classic and both V2 builds produced identical pixels. Preserve O's Classic-only Tomato 17, S's center-only BBQ 35 warning and N's late orange juice 23 in comparisons.

## Evidence at `7143fee`

These measurements reuse five development recordings. Letters such as T, U and V identify request schedules. Different schedules, repeated timings and synthetic tests add no independent recordings. Compare prepared CAD playback, single-photo editing, fixed-clock replay, real-time Chrome on recordings and physical-camera tests separately.

| Evaluation | Result |
| --- | --- |
| Fixed 20 Hz timestamps, every frame submitted | Classic 126/218; V2 139/218 (45/45 steady, 65/70 movement, 29/103 turns). Placement report unchanged from `ec2f02a`. |
| Matched replay through V: 8,637 requests, 116 locks, 25 schedules | Classic 2,242/3,296; `ec2f02a` 2,324; `7143fee` 2,330. Turns improved from 425 to 431/1,250. Ignoring latency, every previously accurate V2 placement still passed. |
| Same replay, late server replies counted as misses | Previous V2 2,320 → 2,308. All 44 changed replies met the deadline in this replay. Unchanged replies were slower in separately timed runs. In alternating two-thread repeats, T 29 met the deadline only 2/6 times. |
| Orientation on 225 shared BBQ turn estimates | Mean 24.88° → 18.79° across 13 distinct source frames. Four errors of at least 90° remained on D. |
| Real-time Chrome on recordings | Earlier S 113/218 and T 101/218. Updated U 57/218 (5/103 turns, 128 skipped visible frames), V 77/218 (8/103 turns, 100 skipped, one misplaced). Different submission times prevent a direct speed comparison. |

All 2,986 painted V2 replies were measured. All 4,671 hidden-target requests stayed clear, with zero mask spill. The release passed 460 core and 35 additional tests, 105 expiry assertions, 134 tests in the extracted ZIP, 286 packaged replay responses, 414 recorded HTTP checks and 62 T BBQ snapshots. Chrome checked 5,707 comparison pairs. The viewer shows saved comparisons; it cannot measure live performance.

## Run and verify

Run from the repository root in PowerShell with the [Studio Python 3.10 environment](README.md#run-visualizeit-ar-studio-locally) and working OpenGL. If using the README virtual environment, substitute `.\.venv\Scripts\python.exe` for `py -3.10`. Check `http://127.0.0.1:8765/api/status` before reusing a server. Use a separate port for tests if the workspace is in use.

```powershell
.\Start_VisualizeIT_Studio.bat --no-open --port 8765
```

In another terminal, start with the relevant tests. The sample photo [docs/sample-card.png](docs/sample-card.png) and synthetic checks need no webcam.

```powershell
py -3.10 scripts/check_studio_camera.py
py -3.10 -m unittest bench.test_instant_target.TestFlowRetryOptIn bench.test_instant_target.TestCameraViews bench.test_studio_server
py -3.10 -m unittest bench.test_live_pipeline bench.test_relocalizer bench.test_motion_model bench.test_occlusion_mask bench.test_recorded_cache bench.test_gpu_overlay
```

For [fixed-clock replay](docs/studio-v2.md#replay-the-five-recordings), first confirm `.cache/hd-showcase/` contains BBQ, Corn, orange juice, Pudding and Tomato with manifests, images, masks, scoring meshes and annotations. Use a fresh output directory:

```powershell
$run = "artifacts/studio-v2-$(Get-Date -Format yyyyMMdd-HHmmss)"
New-Item -ItemType Directory -Path $run -ErrorAction Stop
py -3.10 scripts/bench_camera_v2.py --output "$run/placements.json" --timings "$run/timings.json"
```

### Before claiming a tracking improvement

1. Reproduce the failure on the reference revision. Match lock, image bytes, timestamps, order, intrinsics, selection and mask settings. Use annotations only after tracking for scoring. Never tune on reserved holdouts. Keep timing runs serial and preserve adverse results, including failures of the unchanged 8 ms median masking test.
2. Apply the [scoring rules](docs/studio-v2.md#how-recorded-frames-were-scored). Require a painted visible center, at least 7/9 visible probes and both center and mean visible-footprint error ≤10 px at 720p equivalent. Score the last reply per source frame per schedule. Check every reply for hidden paint and spill. Report orientation relative to the lock separately.
3. Compare matched replay, then repeat [real-time Chrome validation](docs/studio-v2.md#what-chrome-actually-displayed). Count skipped, withheld, expired, undrawn and misplaced visible frames as misses. Separate browser age from server timing. Exclude lock frame zero on full timelines; movement is 10–23 and turns 24–119. Report gains, losses and distinct source frames.
4. Repeat [interruption and wrong-panel controls](docs/studio-v2.md#interruption-checks). Reference results include 216 clear BBQ interruption frames, 180/216 measured returns, and zero wrong-panel renders across the 256 R cuts and the separate 547-jump suite.
5. For distribution changes, preserve the prior ZIP before `py -3.10 scripts/package_studio.py` overwrites `dist/VisualizeIT-Studio-V2.zip`. Verify the extracted files, HTTP behavior, exports and browser controls. Check the staged diff, commit only intended paths and verify the remote branch after an authorized push.

## Local evidence and boundaries

- On the original workspace, `.opencode/artifacts/studio-v2/` holds ignored evidence. `carton/` and `panel/` are immutable earlier experiments. `panel/live10/` is T. `gap/` holds the `7143fee` investigation, `rerun/`, U (`live11/`), V (`live12/`), `orientation.log`, `transitions.log`, `subset.log`, `package.log` and the passing `audit-2.log`. The first audit lacked two interruption reports; the rerun included both. Preserve both logs.
- Those local scripts are pinned to historical inputs, revisions and output directories. Read them before reuse, write new experiments elsewhere and use `gate.good` plus `metrics.classify` for full placement scoring. The local `dist/Studio-V2-comparison.html` opens on T BBQ 29. A fresh clone lacks the recordings, viewer and local harness. State which checks were possible.
- Keep raw recordings, caches, generated artifacts, browser logs, credentials, local `.ignore` and empty root Studio files out of Git. Leave the paused hourly automation stopped unless the user asks to resume it.

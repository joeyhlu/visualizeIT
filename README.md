# VisualizeIt

## Run VisualizeIT AR Studio locally

Studio V2 starts a camera lock from one view of a flat or cylindrical surface. It can learn up to six additional views during that lock. **Classic** remains available in **Camera / photo**. The engine selector applies to the next camera lock; opening a photo and playing a prepared clip use their existing paths.

On Windows, double-click **[Start_VisualizeIT_Studio.bat](Start_VisualizeIT_Studio.bat)**. Leave the terminal open and use [http://127.0.0.1:8765/](http://127.0.0.1:8765/). The launcher uses `.venv` when present, then the current user's Python 3.10 installation, then `python` on PATH. To start without opening a browser or choose another port, run `./Start_VisualizeIT_Studio.bat --no-open --port 8766`.

For a fresh Windows environment, run these commands from the repository root with Python 3.10 and a working OpenGL graphics driver:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy==1.25.1 scipy==1.14.0 Pillow==10.0.0 opencv-python==4.10.0.84 moderngl==5.9.0 glcontext==2.5.0
.\Start_VisualizeIT_Studio.bat
```

1. With recordings in `.cache/hd-showcase`, pick **Demo clip** → **Prepare smooth playback**. After analysis, pause and scrub to a frame. Without the optional clip cache, choose **Camera / photo** → **Open photo**, select the surface type and width, draw a box around a textured area and choose **Lock selection**.
2. Choose **Flat decal**, enter `neon shield` and click **Generate design**. Drag the artwork to reposition it. **Foreground mask** and **Split view** let you inspect occlusion. The local design presets work without a provider key.
3. Click **Save PNG** below the viewport to download the composited frame. The PNG link in the design panel exports the artwork alone.

To try Studio without a camera or recording, open [the sample card](docs/sample-card.png) as a photo. Choose **Flat** and draw a box around the entire green card, including the border.

For a live test, choose **Camera / photo** → **Start camera**, grant access, and frame a distinctive printed label. Set the surface and width, draw a tight box around the print and click **Lock selection**. Start facing the label and turn it slowly. If the artwork disappears, show the same print again. **Select again** starts a new lock without switching cameras. Fast turns and nearly edge-on labels can still lose tracking.

On five development recordings at a simulated 20 Hz, V2 placed the design accurately on **65 of 70 movement frames and 29 of 103 turn frames**. Classic scored 58 and 23 respectively. Those scores stayed the same in this update.

V2 now checks sudden rotation after a capture gap on a cylinder. Replaying the exact requests from Chrome run T reduced the BBQ bottle’s orientation error at frame 26 from **59.9° to 14.3°**. The design stayed within the placement limit on frames 29 and 31, where the previous build lost tracking. Rotation was still about 25° off on those frames, and V2 hid the design at frame 34.

Across 23 historical request schedules, the check added six accurate placements on four distinct BBQ frames. The score rose from 2,177 to 2,183 out of 3,078. Counting server replies later than 250 ms as misses reduced the score from 2,175 to 2,162 in these separately timed replays.

In two real-time Chrome runs on those recordings, V2 displayed accurate overlays on **57/218 and 77/218** visible frames. It covered 21/70 and 35/70 movement frames, but only 5/103 and 8/103 turns. The second run misplaced one overlay on BBQ frame 30. The previous build displayed 101/218 on a different submission schedule. The replay gains did not translate into better display coverage in these runs. Fast rotation remains unreliable, and physical-camera performance is unverified.

Run `.\.venv\Scripts\python.exe scripts\check_studio_camera.py` for a synthetic movement, rotation and blackout comparison without camera access. See [Studio V2 results and limitations](docs/studio-v2.md) for the matched recording tests, browser checks and scoring rules.

To verify the local server, renderer and playback cache, run `.\.venv\Scripts\python.exe -m unittest bench.test_studio_server bench.test_recorded_cache bench.test_gpu_overlay` in a separate terminal. Prepared playback uses cached measurements and cannot establish live-camera speed.

## Draw designs with AI

The built-in shapes are free and work offline, but they only cover crowns, gems, stars, badges and simple patterns. To draw anything you can describe, Studio can use OpenAI's image model (`gpt-image-2.6-flare`).

1. Create a key at [platform.openai.com/api-keys](https://platform.openai.com/api-keys) and add a few dollars of credit. A ChatGPT subscription does not cover this. At December 2026 prices each design costs about 5 cents.
2. In PowerShell, run `setx OPENAI_API_KEY "your-key"`. Close every terminal, then start Studio again. Never put the key in a file inside this repository.
3. In **Customize your design**, choose **AI drawing**. Describe the design, pick what it is for, and choose how many options you want. Put words that must appear in quotes.
4. Click the option you like to place it on the object. **Redraw with this change** alters the chosen one, for example "make the background navy".

Stickers come with a see-through background. Labels, covers and patterns fill their whole shape. Descriptions, and the chosen design when you ask for a change, are sent to OpenAI; camera pictures are not. Every design is saved at full size in `.cache/designs`.

On a phone, start the phone page on the same computer, scan its code, then tap **Design** and **Generate**. The key stays on the computer and is never sent to the phone. Only a phone that scanned the code can draw, and one run of the phone page draws at most 60 pictures.

For a recorded video, add `--kind sticker`, `label`, `cover` or `pattern` to `--prompt`:

```powershell
.\.venv\Scripts\python.exe scripts\map_video.py --video walk.mp4 --prompt 'coffee label with a sleepy owl, saying "Night Owl"' --kind label --output mapped.mp4
```

## Put a design into a recorded video

Film a still object while you walk around it. Install two more packages once:

```powershell
.\.venv\Scripts\python.exe -m pip install pycolmap imageio-ffmpeg
```

Start Studio, choose **Use a recorded video** (or open `/video` on the same address), or **Use a recorded video** in the phone page's menu, upload the clip, tap the object and choose a design. Clips can be up to 90 seconds and take up to two minutes. Solving the camera starts during your choice of spot and design, so most of the wait is over by the time you press **Make the video**. The work happens on the computer running Studio; uploads and results stay in `.cache/video-studio` and are removed when Studio closes. After a result, moving or changing the design on the same moment is much quicker, because the camera is already solved.

The same thing from the command line:

```powershell
.\.venv\Scripts\python.exe scripts\map_video.py --video walk.mp4 --design logo.png --output mapped.mp4
```

Click the object and press Enter. The design lines up with the clicked side's edges, wraps around a bottle where you clicked, or follows a curved shape such as a shoe. To choose the area yourself, draw a box instead. Without the window, use `--click 0.5,0.4` or `--box 0.3,0.2,0.7,0.8`. If the clicked spot is too plain or shiny to measure, you are asked to click another one. If a click picks up only a picture printed on the object, click a plainer spot, or pass a rough `--box` with `--snap` to line up with the edges inside it. `--shape` forces `planar` or `cylinder`. Use `--prompt "neon shield"` instead of `--design` to generate a design from the built-in shapes. `--frame`, `--scale`, `--dx`, `--dy` and `--rotate` adjust the placement. The design takes on the shadows, glare, brightness and movement blur of the object under it, and its colours shift to match the light and tones around it. `--color-match 0.5` shifts them less, which helps with brand colours, and `--no-shading` leaves the design untouched. The output keeps the original sound. ffmpeg comes from PATH or from `imageio-ffmpeg`; without either, the video is silent and most browsers cannot play it.

This path (`bench/video_map.py`) solves the camera movement from the whole scene, so the object needs only a little visible detail. It then locks the design to the object's own print in every frame, and finds the place again after the object has been out of view. Quick jerks that throw the object out of the frame and back are fine too, though the design can be missing or slightly off in the few most blurred frames. It assumes the object and most of the background stay still. It does not yet handle a moving object, cloth that changes shape, or hands passing in front of the design. Shading is measured from changes over the clip, so light that never changes is partly a guess, and small sharp highlights come out softer.

## Click and hand control in Studio

While choosing a target, click the object instead of drawing a box. Click the same spot again to step out from a printed picture to the whole cover. With the camera running, turn on **Hand control**, pinch thumb and index finger to hold the design and move your hand to slide it. Pinch with both hands to resize and turn it. A closed fist also holds. Let go to leave the design there.

The click and hand models (6 MB and 8 MB, from Google MediaPipe) download on first use to `~/.cache/visualizeit`, or to the folder in `VISUALIZEIT_MODELS`. They run on your computer; camera pictures are not uploaded. Hand control has been tested on photos and a simulated camera, not yet with a physical one.

## Phone camera

Point a phone at a printed object, tap it and press **Use object**. The design stays on that side while you walk around it, and comes back after the object has been out of view.

On Windows, double-click **[Start_VisualizeIT_Phone.bat](Start_VisualizeIT_Phone.bat)**. Elsewhere:

```
pip install cryptography segno numpy pillow
python scripts/run_phone.py
```

1. Connect the phone to the same Wi-Fi as the computer and scan the QR code.
2. The phone warns about the certificate once, because your own computer made it. Continue to the page.
3. Press **Open camera**, tap a printed part of the object, then press **Use object**. Drag, pinch or twist to adjust the design.

If the page does not open, allow Python through the Windows firewall for private networks. If Wi-Fi blocks devices from each other or the phone refuses the camera, install [cloudflared](https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/downloads/) and add `--tunnel`. That link is public while the window is open.

Everything runs in the phone's browser and camera pictures are not uploaded. `python -m tools.build_phone_site` builds the page as plain files, so it can be hosted and used with no computer. Plain, clear and shiny objects are often lost, and it has not been tried on a physical phone yet. See [phone camera details and results](docs/phone-camera.md).

## Build the Studio ZIP

From a checkout of `v2`, run `py -3.10 scripts\package_studio.py`. This creates `dist\VisualizeIT-Studio-V2.zip` with the launcher, sample card, Studio source and camera checks. Extract it before launching. The recipient needs the Python packages listed above. Recordings and local settings are excluded. See [recorded playback checks](bench/OFFLINE_PIPELINE.md#prepared-studio-playback) for the separate browser benchmark.

## Other prototypes

VisualizeIt explores how designs can be mapped onto 3D objects. The comparison viewer plays saved frames, masks, and poses from prerecorded footage; it does not track a live camera. The separate initialized prototype below provides PC frame processing and a browser camera client.

Tracking and mapping results are experimental. Independent accuracy, broader object coverage, live performance, and phone validation remain unverified. The Unity mobile project is a deferred source scaffold, and the reconstruction server has not been implemented.

An initialized geometric tracking prototype includes a local frame-processing service, a browser camera client, and frozen dataset-reference evaluations. See [prototype launch and evidence](docs/prototype.md). The ten-object run completed with zero quality passes. A later tracker repair passes synthetic controls; independent human accuracy, sustained live 30 FPS and physical-phone validation remain unmet.

## Run the offline tools

The synthetic camera bench renders the fixture meshes and measures mapping behavior with known camera poses. It does not estimate poses or represent phone performance. Use Python 3.12 with the pinned packages in `bench/requirements.txt`. The wrapper also exports the C# meshes using the standalone compiler bundled with an installed Unity Editor; this geometry export does not build the phone app. Set `-UnityEditorRoot` if the editor is outside the wrapper's default path:

```powershell
powershell -ExecutionPolicy Bypass -File tools/run-bench.ps1 -Python '<python-executable>' -UnityEditorRoot '<installed-editor-path>'
```

The offline mapping and recorded-footage pipeline has separate stages. Use Python 3.12 with the pinned packages in `bench/requirements-real.txt` and pass its executable explicitly; the wrapper's default points to a Codex-specific runtime. Its verification entry point is:

```powershell
powershell -ExecutionPolicy Bypass -File tools/run-offline.ps1 -Stage Verify -Python '<python-executable>'
```

See [the bench guide](bench/README.md) and [offline pipeline guide](bench/OFFLINE_PIPELINE.md) for prerequisites, experiment stages, and report locations. Generated reports are written under `artifacts/`. To serve existing reports locally:

```powershell
python -m http.server 8876 --bind 127.0.0.1 --directory artifacts
```

Open the report's path under `http://127.0.0.1:8876/`. A source-level geometry and native-code check is available with `powershell -ExecutionPolicy Bypass -File tools/verify.ps1`; it does not compile the Unity project.

## Mobile and server status

`native-ios/` contains the new native SwiftUI iPhone application and Xcode project, with AVFoundation camera capture, glass design screens and an authenticated client for the pinned GoTrack pose bridge. It does not embed a website. Open [the iPhone setup guide](native-ios/README.md) for installation from a Mac. This is source delivery: no signed app, iOS build, exact visual comparison or physical-phone tracking validation has been completed. See [native mobile status](docs/native-mobile.md) and [native pose contract](docs/native-pose-contract.md) for the required runtime, geometry and admission configuration.

`mobile/` contains a Unity fixture-app scaffold. Unity 6 import, platform compilation, camera AR, and physical-device behavior have not been verified; no installable phone build is available. Unity setup remains deferred. When resumed, the editor bootstrap exposes **VisualizeIt → Build Android APK** and **VisualizeIt → Export iOS project**. These entry points still require the supported Unity editor and platform modules, and their builds need validation. See [device validation](docs/validation.md) and [observed status](docs/status.md).

`server/` contains the reconstruction milestone specification only. There is no implemented or deployed server or model worker. See [server scope](server/README.md).

## Repository layout

| Path | Contents |
|---|---|
| `bench/` | Synthetic surface and camera experiments, scanned-object mapping, and offline recorded-footage tracking research |
| `mobile/` | Deferred Unity source scaffold for fixture placement and design previews |
| `native-ios/` | Native SwiftUI iPhone UI, camera and trained-pose service client; build/device validation pending |
| `native/` | C++ coordinate-conversion boundary; no moving-object tracker |
| `server/` | Reconstruction service specification; no implementation |
| `reference/` | Original hackathon source retained as a pinned reference; see its [README](reference/README.md) |
| `tools/` | Offline run, geometry export, source verification, and annotation-scoring utilities |
| `docs/` | Project status and validation procedures |

The original source and dependency pins are retained under `reference/qhacks2025/`; the reference is not a dependency of the current project. Current experiment limitations and evidence are recorded in [model-quality status](bench/MODEL_QUALITY.md) and [project status](docs/status.md).

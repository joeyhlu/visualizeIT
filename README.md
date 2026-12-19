# VisualizeIt

## Run VisualizeIT AR Studio locally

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

To verify the local server, renderer and playback cache, run `.\.venv\Scripts\python.exe -m unittest bench.test_studio_server bench.test_recorded_cache bench.test_gpu_overlay` in a separate terminal. See [recorded playback checks](bench/OFFLINE_PIPELINE.md#prepared-studio-playback) for the browser benchmark. Prepared playback uses cached measurements and is not a live-camera FPS test.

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

# Phone-only version

The `phone-lite` branch is the version that runs on a phone with no computer
behind it. Build it with `python -m tools.build_phone_site` and see
[phone-camera.md](phone-camera.md#run-on-the-phone-alone) for hosting.

| Feature | On the phone alone |
|---|---|
| Camera, tapping an object, tracking | Works |
| Patterns, colours, text and imported pictures | Works |
| Design on a recorded video | Works, up to 90 seconds, sound kept |
| AI drawing | Built, with the person's own OpenAI key. Not yet tried against OpenAI |
| Opening again without a connection | Works after the first visit, except AI drawing |

The first visit downloads about 14 MB when the host compresses files. Nearly all
of it is the outline model (5.8 MB), MediaPipe (4 MB) and OpenCV (3.5 MB).

To try it on a phone before it is hosted, run `python scripts/run_phone.py
--phone-only`. The computer only hands out the files, over Wi-Fi. Reopening without a
connection cannot be tried this way, because phones refuse to store pages from a
self-made certificate; `--tunnel --phone-only` avoids that.

## Recorded video

`phone-video.js` answers the same requests as `bench/video_studio.py`, so the page
in `bench/web/video/` is shared. The build puts it at `video.html`. Videos are read
and written with [Mediabunny](https://mediabunny.dev) (MPL-2.0) on top of the
browser's own decoder and encoder, which needs iOS 16.4 or later.

1. The tracker of the camera page follows the object from the tapped moment
   forwards, then backwards.
2. Meanwhile `phone-scene-worker.js` works out where the camera was in every frame
   from everything in view (`phone-scene.js`). The object needs no print of its own
   for this, but it has to stand still, and the camera has to move around it.
3. The object is outlined in ten frames from around it. Those outlines give a round
   shape, which may taper like a cup. Print and scene points give a flat side. The shape
   that agrees with what was followed is used. Where the tracker lost the object, the
   camera's path carries the design instead. If the two disagree, the object was
   moved, and only the tracker's result is used.
4. Print seen through clear glass belongs to what is behind it. When the outlines of
   a round object do not fit together, they are taken again at the distance of the
   ground at its foot.
5. A flat side is outlined in up to eight frames. Only the tapped side lines up in all
   of them, so other sides and the background drop out. The design is laid out in
   the frame that shows the side largest.
6. Every frame is drawn at its own measured position and encoded. Positions are
   never averaged. Gaps of up to eight frames in the camera's path are bridged.

Results, judged in close-up strips of the finished videos, in an emulated iPhone. The
first 21 clips are the walk-arounds of
[phone-camera.md](phone-camera.md#results-so-far); 29 more were added later. The
tapped moment was the first frame, or a later one where the object starts edge-on.

| | First 21 | Later 29 |
|---|---|---|
| Right spot whenever the tapped side is in view | 19 | 26 |
| Right spot, but slightly past the edge from the side | 1 | 1 |
| Wrong: too large, over a handle, or lost | 1 | 2 |

Of the 29 later clips, 20 were right the first time they were tried. The rest were used
to improve steps 3 and 4, so the final counts are not a first-try score.

Known limits:

- `book_20_35`: the design is too large, because the outline includes the cushion.
- `cup_46_4`: the design covers part of the handle.
- `camera_9_15`: neither flat nor round. The design floats and is then hidden.
- `bottle_12_8` and `bottle_8_11`: narrower at the label than elsewhere, so the design
  sticks out slightly past the edge from the side.
- An object that is moved during the clip is followed by its print only.

A 30 second clip with sound took about 1 minute 50 seconds on a cloud CPU, of which 80 seconds
pass while the person chooses a design. It is not lit like the computer version.

## AI drawing

`phone-ai-local.js` replaces the computer: the person pastes their own OpenAI key on
the phone. It is kept in that browser only (`localStorage`) and sent only to OpenAI.
Anyone who can open that browser, or any other page on the same web address, could
read it, so use a key with a low spending limit and never build a key into the page.
On GitHub Pages every project of one owner shares an address.

## Left to do

1. Try it on real iPhone and Android phones: camera permission, speed, heat, video
   formats (iPhones record HEVC, which the test browser cannot open).
2. One real AI drawing with a real key.
3. Hosting, after the owner's go-ahead.
4. A smaller OpenCV build with only the functions `phone-tracker.js` uses.

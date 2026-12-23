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
2. Frames are measured again where the object was lost, or where its shape was not
   yet known.
3. A flat side is outlined in up to eight frames. Only the tapped side lines up in all
   of them, so other sides and the background drop out. The design is laid out in
   the frame that shows the side largest.
4. Every frame is drawn at its own measured position and encoded. Positions are
   never averaged.

Results, judged in close-up strips of the finished videos, in an emulated iPhone
on the 21 walk-arounds of [phone-camera.md](phone-camera.md#results-so-far). The
tapped moment was the first frame, or the middle one for two books that start
almost edge-on (`book_31_44`, `book_45_10`).

| | Clips |
|---|---|
| Right spot throughout | 12 |
| Right spot, hidden for half a second (`book_45_10`) | 1 |
| Right until the tapped side turns away | 2 |
| Follows, but too large for the object (`book_20_35`: the outline includes the blanket) | 1 |
| Lost early: plain or clear bottles and a clear cup | 5 |

Step 3 was tuned on these clips. A 30 second clip with sound took about a minute on
a cloud CPU. It is not lit like the computer version, which also keeps
objects with little print better, because it solves the whole scene.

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

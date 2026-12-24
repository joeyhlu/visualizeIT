# Phone-only version

The `phone-lite` branch is the version that runs on a phone with no computer
behind it. Build it with `python -m tools.build_phone_site` and see
[phone-camera.md](phone-camera.md#run-on-the-phone-alone) for hosting.

| Feature | On the phone alone |
|---|---|
| Camera, tapping an object, tracking | Works |
| Patterns, colours, text and imported pictures | Works |
| Recording in the camera page and carrying on with that clip | Works, up to 90 seconds, no sound |
| Design on a recorded video | Works, up to 90 seconds, sound kept |
| AI drawing | Built, with the person's own OpenAI key. Not yet tried against OpenAI |
| Opening again without a connection | Works after the first visit, except AI drawing |

The first visit downloads about 14 MB when the host compresses files. Nearly all
of it is the outline model (5.8 MB), MediaPipe (4 MB) and OpenCV (3.5 MB).

To try it on a phone before it is hosted, run `python scripts/run_phone.py
--phone-only`. The computer only hands out the files, over Wi-Fi. Reopening without a
connection cannot be tried this way, because phones refuse to store pages from a
self-made certificate; `--tunnel --phone-only` avoids that.

## From camera to finished video

`phone-link.js` joins the two pages. It is only in this build. The pages stay separate,
so that a phone frees the camera page's memory before it works on a video.

- **One design.** The newest design, whether a pattern, an AI drawing or a picture, is used
  in both pages. A picture uploaded in the video page is there in the camera too.
- **Record.** The camera page records what the camera sees, without the design. The
  video page opens the clip and puts the same design on the same place, with the size,
  turn and position it had. The design is then worked out again from the whole
  clip, so it does not depend on how well live tracking did. An object
  that is outlined but not yet confirmed counts as chosen. A design that was put on
  during the recording is looked for at the moment it was first there.
- **Create.** The video page can send the person to the camera page to make a design, and
  "Back to my video" returns to the same video and place.
- **Continue with your last video** opens the last clip again.

The clip and the design are kept in the browser's own storage (IndexedDB
`visualizeit-link`). The clip is removed when another is chosen, with "New video", or when the
page looks for it after a day. Private browsing on iPhones cannot store files, so clips up to
200 MB are kept as plain bytes there. Without any storage the pages still work, each on its own.

The recording has the size of the live camera picture, usually 720p. A video from the
phone's own camera app is sharper. The microphone is not used.

The camera page is reached only through `PhoneCamera.link` (`design`, `adopt`, `placement`,
`use`, `spot`, `status`), so live tracking can change without touching this.

Checked from start to finish in Chromium with a clip as its camera, and in WebKit. In
WebKit the design was not tapped on in the live camera before recording.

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

## Phones and browsers

| Phone | Camera page | Recorded video |
|---|---|---|
| iPhone, iOS 17 or later, any browser | Works | Works |
| iPhone, iOS 16.4 to 16.6 | Works; finding the object briefly holds the page | Same |
| iPhone, iOS before 16.4 | Not tested | Says to update |
| Android with Chrome, Edge, Opera or Samsung Internet | Works | Works; HEVC needs a phone that can decode it |
| Android with Firefox | Not tested | Says to use Chrome or Samsung Internet |

"Works" comes from browser engines on a computer, not from phones: Chromium 1243 for
Android, and WebKitGTK 2.52 (Safari's engine) for iPhones. Version limits come from
[caniuse](https://caniuse.com/webcodecs) and the
[Safari 17 notes](https://developer.apple.com/documentation/safari-release-notes/safari-17-release-notes).

What was done for phones that lack something:

- Workers got WebGL in iOS 17. Before that the object finder runs in the page
  (`phoneSegmentWorker` in `phone-track-client.js`).
- Trimmed videos keep hidden frames with times below zero, which some decoders stop
  at. `phone-video.js` moves those times up for the decoder and back afterwards.
- The first frame is decoded while opening, so a video that the phone only claims to
  support is refused at once, with advice.
- Videos above 3 megapixels, and phones with less than 4 GB, read the clip twice in turn
  instead of at the same time. That is slower but needs less memory.

One scene was converted to what phones record, since only the clips' own H.264 files
were at hand. Every video that opened kept its direction, length and design.

| Video | WebKit | Chromium |
|---|---|---|
| H.264: 1080p, 720p, 60 per second, uneven frame times, trimmed, fragmented | Works | Works |
| HEVC: 8-bit, 4K, HDR (HLG as on iPhones, HDR10 as on Samsung) | Works | Refused: this build has no HEVC. Real phones usually have it |
| VP9 | Works | Works |
| AV1, 10-bit | Refused | Works |
| MPEG-4 part 2, from phones before about 2010 | Refused | Refused |

Ten different objects (two books, a box, three bottles, three cups and a shoe) were also run
in WebKit, five of them converted to HDR HEVC. All ten kept their design, one only
after step 4 above was made to look again more readily.

HDR colours looked faded in WebKitGTK. Apple's own version had
[the same fault](https://bugs.webkit.org/show_bug.cgi?id=240972), fixed in 2022, but this
still needs a look on a real iPhone.

Screens from 320 to 852 points wide were checked upright and sideways, plus an open
foldable and a tablet.

## AI drawing

`phone-ai-local.js` replaces the computer: the person pastes their own OpenAI key on
the phone. It is kept in that browser only (`localStorage`) and sent only to OpenAI.
Anyone who can open that browser, or any other page on the same web address, could
read it, so use a key with a low spending limit and never build a key into the page.
On GitHub Pages every project of one owner shares an address.

## Left to do

1. Try it on real iPhone and Android phones: camera permission, recording, speed, heat
   and HDR colours.
2. One real AI drawing with a real key.
3. Hosting, after the owner's go-ahead.
4. A smaller OpenCV build with only the functions `phone-tracker.js` uses.

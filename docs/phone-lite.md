# Phone-only version

The `phone-lite` branch is for the version that runs on a phone with no computer
behind it. Build it with `python -m tools.build_phone_site` and see
[phone-camera.md](phone-camera.md#run-on-the-phone-alone) for hosting.

| Feature | On the phone alone |
|---|---|
| Camera, tapping an object, tracking | Works |
| Patterns, colours and text from the Generate screen | Works |
| Importing a picture | Works |
| Opening again without a connection | Works after the first visit |
| AI drawing (`phone-ai.js`) | Hidden. The computer holds the image service key |
| Design on a recorded video (`/video`) | Hidden. The computer solves the camera path with pycolmap |

The first visit downloads about 14 MB when the host compresses files (31 MB when
it does not). Nearly all of it is the outline model (5.8 MB), MediaPipe (4 MB)
and OpenCV (3.5 MB).

## Left to do

1. Try it on real iPhone and Android phones. Everything so far ran in an emulated
   phone. Check the camera permission, speed, heat and battery.
2. Recorded video on the phone: play the chosen file through the same tracker
   and record the result. It will be less accurate than the computer version,
   which looks at the whole clip before placing the design.
3. AI drawing without the computer: a small hosted service that keeps the key,
   with a spending limit. The key must never be put in the page.
4. A smaller OpenCV build with only the functions `phone-tracker.js` uses.
5. Hosting, after the owner's go-ahead.

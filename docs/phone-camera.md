# Phone camera selection preview

Open `/camera` from the design studio, or use **Try this artwork with the camera**
to transfer the current artwork recipe locally. The transfer contains no camera
image, token or photograph and is removed from session storage when consumed. Use
**Back to design studio** to return the current generated artwork for editing,
PNG download or saving after pairing. Unsubmitted prompt drafts are excluded;
the returned design is unsaved and is never uploaded automatically.

The camera home has three actions: **Ask**, **Analyze** and **Design**. The
Analyze circle is exactly 1.3 times the diameter of the side circles. Open the
rear camera, then hold Analyze to request the center object's outline, or tap
an object directly. The camera stays live. A fresh observed outline exposes
**Use object**; pressing it puts the current design on.
The glow indicates the press, not successful tracking. Nothing glows at rest:
buttons light up while pressed and fade when released (`--glow` in `phone.css`). Box sizes, corners and spacing are set at the top of
that file; controls that look smaller keep a 44 px touch area.

The six interface states share neutral dark glass, white primary buttons,
system typography and safe-area spacing:

- **Camera:** circular Ask / Analyze / Design controls; edge light shows only
  while Analyze is held and clears on release or cancellation.
- **Ask:** a full-screen glass conversation with its own close control. This is
  an explicitly labelled local, rule-based idea helper. It collects object,
  shape, material, feature, pattern and color preferences and transfers the brief
  into Generate; it is not a conversational model or photo-understanding service.
- **Add a design:** a bottom chooser with Generate and Upload.
- **Generate design:** one prompt field, character count, horizontally scrolling
  text-only object ideas and a Generate image action. The existing local engine
  draws finite patterns, colors and quoted text. Object-only requests show an
  actionable capability message rather than fabricate object generation.
- **Analyze held:** the same camera layout with an energized ring and rim.
- **Design generated/uploaded:** an independent floating 2D artwork card, with a
  bottom result sheet offering Regenerate and Upload. It spins up from below,
  settles facing forward and persists until closed. Drag tilts it; Move allows
  translation. Release returns the pose to centered rest; pinch, wheel or plus
  and minus adjust zoom. More view controls exposes Rotate, Move, Reset and the
  separately gated Apply action. No 3D geometry or scene anchoring is inferred.

Settings contains camera switching, selection reset, Stop, artwork options,
Refresh app and Back to studio. Scene taps are blocked behind open surfaces;
keyboard focus stays within the active dialog. Reduced motion removes the long
spin, and reduced transparency supplies stronger material backing. Text-bearing
panels and buttons use contrast-budgeted foregrounds over bright footage.
Native phone status bars and browser chrome belong to the operating system.

Import accepts PNG, JPEG and WebP content up to 12 MiB and 24 megapixels. Headers
are checked before decode, EXIF orientation is respected, and the image is fitted
without distortion into a transparent 1024-pixel square. One decode and at most
one newest waiting file are retained. Imported images stay in memory. Their studio
action exports a PNG rather than manufacturing a procedural recipe; generated
recipes retain the existing exact camera/studio round trip.

## How the design stays on the object

Tap the object, check the outline and press **Use object**.
The current design goes on straight away. Drag it to move it, pinch to resize
and twist to turn.

1. `phone-segment-worker.js` outlines the tapped object with MediaPipe's
   interactive segmenter, inside the browser.
2. `phone-live.js` works out where the camera is in the whole room, so the object
   itself may be plain, clear or shiny. It starts learning the room as soon as
   the camera is on, before the tap. One worker (`phone-track-worker.js`) follows
   corners in every frame. A second one (`phone-map-worker.js`, using
   `phone-scene.js`) maps the room and measures the object's shape from its
   outline in several key frames, so a slow map never holds up the picture.
3. `phone-tracker.js` straightens the design to the object's edges and follows
   the object's own print. It leads until the room is known and agrees, and
   whenever the object itself is moved by hand.
4. `phone-grip.js` takes out what is left of a slide. It keeps the look of the object
   around the design from the tapped picture (and a few later ones, for other sides),
   warps it to how it should look now, and measures in the same frame how far the
   object really is from there. The same marks, seen in key frames from several
   sides, give the real curve of the side under the design (the surface kind `sheet`).
5. `phone-panel.js` finds a rectangle round the tapped spot, such as a screen, a closed lid or the
   seat of a chair, and follows its four edges. What is seen in a screen does not belong to it: it
   reflects the room or plays a video. The edges lead only where there is no print, or where the
   print turns out to go its own way. On a printed book or box the print leads.
6. `phone-camera.js` shows every camera picture at once. The tracker's newest answer is a few pictures
   old by then, and `phone-ride.js` carries it to the picture on screen, see "Every camera picture". Poses are never
   averaged over time, because that made the design slide. The drawing itself rides on the print, see below.
7. When neither the room nor the object can be recognised, the design is hidden.
   It comes back in the same place when they are seen again. The tapped side is
   the only side that carries the design.

How the design is made to look right:

- **Round from the first moment.** `roundness` reads the tapped outline. A bottle,
  cup or can gets a curved surface at once, before its shape is measured. How far
  it leans comes from its print where there is enough, else from the outline.
- **A place that fits.** On round things the design stays on the straight part
  (`bandOf`), off the neck and rim. On flat things it lies square and true to the
  edges (`layOn`). On clothes and shoes it is the largest square inside the outline.
  Once shown it keeps that place when the shape is measured again (`steady`).
- **The scene's light.** `phone-light.js` reads the tapped picture for the colour of
  the light, how it falls off across the object, and the darkest and richest
  colours around, and `phone-overlay.js` draws with them.
- **Folds and shine.** The shader compares the live picture under the design with its
  surroundings and lets folds, dents and shine through (`relief`). Where the object
  has strong print of its own this is switched off, so that the print cannot show
  through. The design is otherwise opaque by default.
- **No holes.** Outlines of boxes and books often miss a piece of the print. When the
  rest is nearly the full simple shape, the bites are filled (`whole`).
- **Same place on a better shape.** When the shape is measured again, the design keeps
  its middle, size and turn in the tapped picture (`keep` in `phone-overlay.js`). Only its
  lean and bend change. Placing it afresh made it jump by up to 100 of 1080 pixels.
- **Drawn on the object's own print.** Every measurement of where the design belongs is a
  little off to another side, and drawn as they come the design trembles and jumps. So
  `Glue` in `phone-grip.js` follows the print under the design from one picture to the
  next, to about a tenth of a pixel, and the drawing moves along with that. The measured
  place only pulls at it gently (`Settle` in `phone-overlay.js`): quicker where the look of
  the object says where the place is (`HELD`), slower where only the camera's place does
  (`GLIDE`, at most `SURE` a picture). A drag with a finger shows at once (`put`). Where
  the object has no print, the picture around the design leads.
- **Shown when it is measured.** The first place is a guess, and a design that moves to a
  better one afterwards looks like it slides. So the outline stays until the side is
  measured (`measured` in `phone-live.js`), for 36 pictures at most.
  Round things only wait until it is known which way they stand.
- **Reflections and slow phones.** A reflection moves on its own, so the drawing takes out
  what the print steadily moves against the measured place (`steady`). At few pictures a
  second long moves are easily misread; there the measured place leads.
- **Mugs with a handle.** The sides of the body are taken from the tapped picture (`sides`
  in `roundShape`), or mug and handle are measured as one wide body. A visible rim settles
  that it is round, whatever the outlines or the print say.
- **One bad outline.** Where the look of the object has agreed from many sides, a single
  outline that leaves out the tapped spot is not believed (`known` in `checked`).
- **Short losses.** For up to two seconds the design moves on with the picture
  around it (`coast`), then the object is looked for by its outline. The same bridges
  a doubtful picture or two while the shape is still being measured.
- **Cups.** `rimOf` finds the rim: the outline ends in half an ellipse. That tells a
  cup from a bowl or a box even with a handle, gives its lean, and keeps the design
  between the near side of the rim and the foot.
- **Plain things on a shiny table.** Highlights and a shadow stay with the light, not
  with the cup, and can outvote the room. The mapper then takes the camera from the flat
  table alone (`table`). While few corners back the map (`sees`), the newest
  outline may correct the place of a round thing (`strayed`), the room its turn.
- **No hop when the print is lost.** The places where the print had the design
  (`trace`) set how far away the object is and how far it leans, until its shape
  has been measured. A design that is on show stays on its spot when the
  angle of a flat side becomes known (`stay` in `layOn`).

Things to keep when changing this:

- Phones differ. Lenses from .55 to 1.6 of the picture's long side were seen, so
  the map must stay free to move away from the usual lens (`belief`).
- Phones change the exposure all the time. Corners are followed in a picture
  without its local brightness (`even`), or plain scenes are lost in one frame.
- Measure slides, not stills: compare the middle of the design with the same spot of
  the object over the whole clip, in the page itself. A depth or tilt that is a little
  wrong shows as a slow slide and nothing else.
- Reflections move on their own. `Grip.blind` and `wayward` keep the design from
  following them; `adrift` is the opposite case, a badly measured room.
- The mapper is a second or two behind on a phone. It sends each new key frame's
  place at once (`quick`), before the whole map is worked over, or a quick walk runs
  off the map.
- Round or flat is the choice that goes wrong most, and then the design slides off by
  50 to 300 of 1080 pixels while the camera's place is right. An outline that is the
  same left and right from all sides is round (`level`). Shoes and mugs with a handle are not
  (`never`), and stay that way (`uneven`). While the camera has hardly turned, print that
  fits a flat side wins (`soon`).
- A new shape that would throw the design off the marks it is held by is refused
  (`denies`). When the marks are lost, the whole spot is looked for around where it
  should be, small and soft (`seek`), but only on things with enough marks.
- Two flat sides in one outline, such as a screen above a keyboard, are told apart by
  their marks (`Look.edge`). Only the tapped side then counts for the shape, the grip and
  the size of the design (`cut`). The two sides together must explain two thirds of
  the marks, or a bent chair is split where it has no edge.
- The tapped spot has to lie within the newest outline of the object (`checked`). A place
  that does not, or that is a whole object away from the newest outline, gives way to that
  outline. Before this rule a design could leave a shoe or a clear mug for seconds. Three
  exceptions: a round body measured from several sides stays as it is, a place that lay
  within the newest outline is not called lost (`agrees`), and once the camera has gone
  round by half a right angle the design is hidden instead (`gone`).
- An object tapped partly outside the picture counts as cut off (`open`). Later outlines
  then only say where the spot can be (`part`), not how far away the object is, and they
  decide whether it is round.
- A round body that explains the outlines very well (`clear`) wins over a flat side that
  fits its print badly. On clear glass that print is the table behind it. When no round
  body fits four or more outlines, the object is not round (`none`), whatever it looked
  like from above.
- The lean of a round thing from one outline (`roundness`) depends on how high in the picture it
  is seen and on how its sides run together, not only on how far its foot bows. Its axis is that
  of its body: the long direction of a mug runs aslant through the handle.
- Up in the room (`upward`) is square to the largest plane under the camera that nothing lies
  below. A round thing that stands takes its axis and lean from it (`straight`), and a design on a
  side that stands is upright by it, not by the screen.
- On a flat side the design is turned like most of its edges (`grain`), or along its length when
  it lies there and has few straight edges. This needs the side's measured angle. A design on
  show is never centred or enlarged again. It turns only if it was shown before that
  angle was known and stands more than 11 degrees askew, and shrinks only if it lies well across an edge.
- A design starts in the middle of the tapped side or of the straight part of a round thing, unless
  the tap was clearly nearer to an end.
- The axis of a round fit may not differ by more than 46 degrees from the one the tapped picture
  shows. Without this a shoe once turned into a wide cylinder after five seconds.
- A flat side that fits its print well stands in for the first guess when the newest
  outline speaks against that guess (`fitting`).
- Print that was let go a while ago does not take over again from the room, and one poor
  outline does not overrule a guess that has been standing.
- Measure the drawn design against the object's own texture, frame by frame: how far it moves
  in single frames, not only how far it is off after a while. The tracked place does not show this.
- The movement of the print alone is not enough either. On shiny things reflections move, and a
  small error in the same direction adds up. That is why the measured place still pulls.
- Rows of dots look the same one row farther on. `Glue` refuses a movement that is far
  from what the picture around it did (`ASTRAY`).
- How far a round thing leans, guessed from one outline, can be out by 40 degrees. A
  newer outline from another side corrects it: the axis must stand as the outline does.
- Run a clip four times. Some faults show in one run of four, since the map's timing differs.
- After a loss, a few chance matches must not place the camera (`enough`,
  `near`), or the design comes back in the wrong place. A return is also checked
  against a second key frame (`confirmed`). Things with little print are found again by
  how the whole picture looks (`resembles`).

The room must have something to follow. Still weak: cups filmed from almost
straight above, strongly curved seats, and clear glasses on a plain cloth, where the
design may not turn with the glass. Also the object must stand still unless it has
print of its own.

## Start on a phone

```
python scripts/run_phone.py            # phone and computer on the same Wi-Fi
python scripts/run_phone.py --tunnel   # any network, needs cloudflared
```

On Windows, double-click `Start_VisualizeIT_Phone.bat`. The first start downloads
about 60 MB of pinned, checksum-verified files into `.cache/phone-camera-runtime`.
Scan the printed QR code. Phones allow the camera only over HTTPS, so on Wi-Fi the
computer makes its own certificate and the phone shows a warning once; continue
past it, or use `--tunnel` if the phone still refuses the camera. The link in the
QR code ends in `#key=`, which later features use to reach the computer. The
launcher serves the page's own files only, and none of the studio's routes.

The design studio (`python -m tools.serve_design_studio`) also serves the page at
`http://127.0.0.1:8891/camera` for desktop checks. It accepts `--lan-host`,
`--tls-cert` and `--tls-key` for a certificate the phone already trusts.

## Run on the phone alone

```
python -m tools.build_phone_site       # writes dist/phone-site
```

This makes a folder of plain files (58 MB) for any HTTPS file host. No computer
has to be on, and after the first visit the page also opens without a connection.
Rebuild and upload to update: phones pick up the new version on the visit after.
`.github/workflows/phone-site.yml` publishes it to GitHub Pages when someone
starts it by hand; Pages must first be enabled with "GitHub Actions" as its
source. A hosted page is public, but camera pictures still never leave the phone.
Elements with the class `server-only` are hidden there.

### Home-screen launch

In Safari use Share, then Add to Home Screen. Not yet tried on a physical phone.

## Privacy

Camera frames, masks and imported pictures stay in browser memory. Nothing is
uploaded and there is no server inference. Stop, hiding the tab and leaving the
page close the camera.

## Results so far

Live tracking was replayed on recorded walk-arounds, with the outline half a
second late and the map on its own clock, as on a phone. "Before" is the version
that followed print only. Every score is a first try on clips not used before.

| Clips | Before | Now |
|---|---|---|
| 96 from iPhones (Objectron), share of time on the right spot | 43% | 71% |
| 48 from many phones (uCO3D), share of time the design is missing | 53% | 11% |
| 32 more from many phones, share of time the design is missing | 69% | 9% |

An earlier version of this page said the design held on 35 of those 48 and 26 of
those 32, judged by eye. That was too generous: it was judged with a small flat
marker. Drawn at full size with the page's own code, several of them slid. All
checks since then use that drawing.

With the fitting and light described above, 41 more clips from many phones were
tried. About 27 held properly on the first try. The faults found there were then
fixed, and about 33 held, but those 41 are no longer unseen. On 20 iPhone clips the
design held all the way on 12, against 10 before, and was on the right spot 86% of
the time, against 81% (runs vary by about 4 points; three later runs held 13, 10 and 12). Still weak: plain cups on shiny
floors, where the design does not turn with the cup, plain white cups seen close up,
clear glasses cut off by the picture, and clothes on a chair whose outline takes in the chair.

The first row was measured before the changes for other lenses and
exposure, and the 41 iPhone clips used while building scored the same after them
(77%, then 80%). With pictures at 10 a second and a map three times slower, 19
iPhone clips scored 68% against 43% before. The uCO3D files do not say which
phone filmed them.

The whole page was run in an emulated iPhone 13 on some of these clips. It ran
without page errors, but slower than the replay, and two plain scenes that held
in the replay were lost there. No physical phone has been measured.

### Sliding, 24 December 2026

The scores above count a clip as right while the design is roughly on its spot. A slow
slide passes that. Since then sliding is measured directly: the object's own texture
under the design is followed through the clip, and the distance between that texture and
the drawn design is the error, in pixels of a 1080 wide picture.

| Check | Before | Now |
|---|---|---|
| 21 iPhone clips, typical error | 38 | 3 |
| Largest jump of the drawing on a quick book clip | 69 | 3 |
| Largest jump on a pair of boots | 100 | 29 |
| 14 clips not used before, in the real page in an emulated iPhone, share of time within 15 pixels | 58% | 63% |

The typical error of 38 was measured on the version of the night before; the jumps on the
version at the start of the last round. The 14 clips not used before gained less than the
21. On 12 further unused clips, 8
were typically within 9 pixels. After looking away for 1.5 seconds the design was found
again on 10 of 10 clips, typically 2 pixels off.

Over 100 more clips of books, boxes, shoes, bottles and cups were measured once each. Typical
error by kind: books within 4 pixels on 22 of 23, cereal boxes within 6 on 16 of 20, shoes
within 11 on 12 of 17, bottles within 8 on 10 of 18, cups within 10 on about a third. Many of
the cups are clear glass, where the recorded truth is often wrong, so that third is too low
(see below). The rule on newer outlines
came from these clips. With it the design is more than 150 pixels off 1.3% of the time on 32
bottles and shoes, against 2.6%; the share within 15 pixels stayed the same (76%). Results
differ from run to run by a few points.

In the real page, in an emulated iPhone, the book, bottle, shoe and cereal box were typically
1 to 8 pixels off. A mug was typically 4 to 6 pixels off in two of three runs, and in the third it
went 90 pixels off for about a second.

Cups were then measured in a second way that also works for clear glass: whether the middle of
the design lies on the cup at all. 22 cup clips, version before against version after:

| Check | Before | After |
|---|---|---|
| Design beside the cup, share of time, each run | 2.4%, 1.1% | 0%, 0%, 0% |
| Clear beer mug, error at the end of the clip | 301, 306 | 4, 1, 6 |
| White mug tapped partly outside the picture, beside the mug | 2 of 6 runs | 0 of 11 runs |
| 59 other clips, more than 60 pixels off, each run | 5.8%, 4.3% | 4.5%, 3.5% |
| The same, within 15 pixels | 79.9%, 83.3% | 81.7%, 83.4% |

On most cups nothing changed. The distance from the exact spot did not become smaller on cups
as a whole. A brown loafer that looks like a cup from above was far off in
3 of 5 runs before and still is in some runs, in the first two seconds.

Sliding says nothing about a design that starts at a wrong angle. The angle was therefore measured
against the recorded box of 84 objects, as the largest error of the two directions of the design in
the tapped picture. 83 of them were run again, before the two last rules on size and on mugs
(described below) were added:

| Check | Before | After |
|---|---|---|
| More than 20 degrees off at the first moment | 18% | 16% |
| More than 20 degrees off over the clip | 13% | 10% |
| More than 20 degrees off at the end | 13% | 8% |
| Bottles, typical error at the first moment | 7 | 3 |
| Books, typical error at the end | 5 | 2 |
| Cereal boxes, typical error at the end | 3 | 1 |
| Shoes, typical error at the end | 12 | 11 |

Shoes, cameras and chairs stay the weakest: their first shape is a guess that faces the viewer.
Sliding did not change with this: on 60 clips without cups the design was within 15 pixels 71% of
all frames, against 70%, and on 22 cup clips 37.5% both before and after. Four clear glasses count
as wrong there because their recorded positions are wrong.

Two faults showed only with a square design with writing on it. The design on a cereal box shrank a
little at every change between two shapes. Once the whole side has been measured it now keeps its
size. A black mug was taken for flat after seconds of being round in 2 of 6 runs, and in none of
4 after a rule was added: outlines from more than four sides that fit a round body closely decide.

A pair of white shoes and a camera still slide off for a second or more in about 1 of 7 runs each.
The version before lost the shoes in 1 of 4 runs and the camera in none of 4.

Not solved: on laptops the design still slides 60 to 140 pixels in the first seconds, until
the screen has been measured apart from the keyboard. Clear square bottles, the dark
grip of a camera, and outlines that take in a neighbouring object can still slide.
The recorded camera positions are wrong for clear glass, so those clips were judged by eye.
No physical phone has been measured.

### Shaking, 25 December 2026

Typical distances over a clip hide single pictures, so shaking is now measured from one
picture to the next: how far the drawing moves against the object's own texture. The same
8 iPhone clips, in pixels of a 1080 wide picture:

| | Before | Now |
|---|---|---|
| Trembling (rms), average of the clips | .95 | .29 |
| Clips with a visible jump of 4 pixels or more | 6 of 8 | none |
| Typical distance from its spot, middle clip | 9.6 | 2.7 |

The measurement also marks jumps of about 10 pixels on the plain chair and at the very edge
of the bottle. Looked at picture by picture, the drawing does not jump there.

In the real page in an emulated iPhone the book is typically 4 pixels off, the black mug 7
and the chair 10. Still weak: the chair (12 to 17 pixels late in the clip), dark laptop
screens and clear glass. With only every fourth picture, as on a slow phone, the drawing is
up to 40 pixels off for moments after quick moves. No physical phone has been tried.

### True surface, 25 December 2026

The scores above skipped the white mug, because it has too few points to follow, and its video
showed the label sliding round the mug and vanishing. So the claim that all eight clips held was
wrong. The score now compares nine spots of the drawn label with the true surface, worked out
afterwards from the whole recording. Pixels are of a picture 1080 wide.

| | before | now |
| --- | --- | --- |
| 19 clips, typical distance | 11.9 | 6.7 |
| 19 clips, worst tenth of the pictures | 14.6 | 10.3 |
| 9 clips not used for the repair, typical distance | 6.6 | 5.2 |
| 9 clips not used, worst corner | 19.1 | 11.3 |
| White mug, worst tenth | 32 | 3 to 6 |

What was wrong, and what is done now:

- A rough outline overruled the print on the object after it had been measured well. Print that
  agrees from several sides (`known`) now stands until more than three outlines speak against it.
- Mugs widen and bottles have a shoulder. The round shape has a `taper` and a `swell`, measured
  from the print (`shaped`).
- The first round body and the mapper's newer shape are both tried on the print, and the one that
  fits it better is used (`outdone`).
- A bottle is known by its neck (`bottled`), and what the outline took in beside it is left out.
  Square bottles have necks too, so the print can still say that the side is flat.
- One badly read picture could turn the whole shape. The newest picture must agree with those
  before it. Two in a row that do not are believed.
- The label is about seven tenths of the visible width, so it no longer hangs over the edge.

Still wrong: clear glasses are 50 to 150 pixels off, one shiny wine bottle slides about 40 pixels for a
second in some runs, and a black mug slips about 20 pixels just after placing. The last change,
for flat things on a stand, was made after the 19 clips and checked on eight others and the video.

### Many more clips, 26 December 2026

170 iPhone clips with a recorded true position that had not been used for the repair above (books,
bottles, cameras, cereal boxes, chairs, cups, laptops, shoes) were run, and 34 clips from other
people's phones without one (caps, beanies, jackets, shirts, thermos and water bottles, a toolbox
and more). Good means within 15 pixels nine tenths of the time, bad means more than 40 pixels off
in the worst tenth, in a picture 1080 wide.

| | version of 25 December | now |
| --- | --- | --- |
| All 153 clips scored in every run | 52% good, 24% bad | 50% good, 24% bad |
| 14 bottles | 35% bad | 14% bad |
| 15 cups | 46% bad | 33% bad |
| 34 clips from other phones, by eye | not run | 30 hold |

The first row was measured before the last two repairs (measured corners of a book, and the
rim rule that also caught bottles). Bottles and cups were run again with them, the other kinds were
not. The clips have been used for repairs since, so they are no longer unseen. Runs differ: a clip
can hold in one run and slide in the next.

The recorded position is wrong in many of the bad clips. Of the 42 worst that were looked at, the
label sits still on the object in about half. By eye about 20 of 158 clips really fail. Of the 15
cups the label holds on 13.

What was wrong, and what is done now:

- An object with much print was found again, but few marks agreed because its shape was wrong, so
  the shape was never corrected. Most of the marks now decide, each with a pixel of slack
  (`majority`).
- The width of a cup is taken at the height of the tap. Over its whole height it came out wrong for
  anything that widens, and glasses were taken for flat.
- Marks on a clear glass are often on the table behind it. When few marks fit the round shape
  badly, the outlines and the room lead instead (`clearly`).
- A handle that is filled in hides that a mug is round. A piece is cut off one side, and when a
  clean rim shows then, the outline without it is used (`handled`). Of 838 outlines it changed only
  cups and a beanie.
- A straight cut also takes a piece of a wide foot, and a glass mug stayed "not round": its label slid off sideways. When
  no cut works, what stands out against the other side of the mug is left out. Of 372 outlines this changed three, all
  of glass or china.
- The drawing rides on the print around it, and behind something narrow or clear that print is a table or a shopping
  cart. When an outline shows the measured place on the object and the drawing off it, the drawing goes by the measured
  place alone from then on (`follows`, `loose`).
- A shaking hand turns the phone more than it carries it. Such movement no longer makes key frames (`beyondTurn`): they
  showed nothing new, were blurred, and filled the map.
- After a jerk, one picture may leave only the surroundings to say how the drawing moved. If they say something far from where
  the object's own look has found its place, the look wins (`ease` in phone-overlay.js).
- When a second side of a box or book was found, the label was laid out anew and jumped. Four
  corners that belong to the tapped side now stay (`cut`).

Still failing then: dark or shiny laptop screens, seats of chairs, shoes seen from above, some cameras, a
mug of dark glass, clear square bottles, and an empty clear bottle on a plain floor.

### Screens and other panels, 26 December 2026

The same 170 clips again, one run each of the version above and of this one. 156 have a score in both.
Good and bad as above.

| | before: good, bad | now: good, bad |
| --- | --- | --- |
| All 156 | 50%, 24% | 59%, 18% |
| 19 laptops | 42%, 36% | 84%, 0% |
| 22 chairs | 31%, 27% | 31%, 31% |
| 20 shoes | 45%, 35% | 55%, 30% |
| 22 cereal boxes | 72%, 4% | 77%, 4% |
| 23 books | 86%, 4% | 95%, 0% |
| 15 cups | 20%, 40% | 40%, 40% |
| 14 bottles | 42%, 28% | 57%, 21% |
| 21 cameras | 42%, 28% | 28%, 28% |

The change does not touch how cups, bottles and cameras are followed, so their differences show how
much one run differs from the next. The clips were used while this was built. After the full run three
rules were added (hidden from behind, hidden when covered, one new start at most); 11 clips were run
again with the first and the last of them, 8 with all three.

- The edges of a screen lead (`phone-panel.js`). Before, the label followed reflections in dark
  screens and the pictures on lit ones, up to 235 pixels off. Those clips are now at 1 to 11.
- An edge of the screen and that of the lid next to it look alike. The nearer one is taken, after each
  was measured at its best place.
- The outline of a lid has round corners, so a rectangle may reach a little beyond it there.
- A rectangle that is no flat side of the room is dropped (`bent`), such as the front of a lid with a
  line on the table behind it.
- A flat thing taken for round at first is looked at again where the design came to lie. The label on a
  plain brown loafer no longer flies off (about 330 to 40 to 60 pixels), but it lies over the opening and
  not on the toe that was tapped.
- Drawn straight from its edges a panel trembled about twice as much as a printed book. The drawing now
  goes with the picture and is drawn to the edges (`drawn`): .5 to .7 pixels before, .2 to .5 now, and the
  largest jump on the mirror-like screen 25 to 5. Added after the full run, checked on 16 laptops and 5
  chairs: the distances stayed the same.

Still failing then: a black lid on black stone (about 35 pixels off from the start, 4 before this change), a lid seen almost from
its edge, round and moulded chairs, clear glasses, some cameras, the loafer and one pair of boots.

### Clear glasses, dark mugs, round seats and a black lid, 26 December 2026

The things left over from the round above were looked at one by one. 160 clips were run, 156 have a score in
both. Two repairs came after that run, see below.

| | version above: good, bad | now: good, bad |
| --- | --- | --- |
| All 156 | 59%, 18% | 60%, 18% |
| 15 cups | 40%, 40% | 40%, 26% |
| 22 chairs | 31%, 31% | 40%, 27% |
| 19 laptops | 84%, 0% | 84%, 0% |
| 20 shoes | 55%, 30% | 45%, 30% |
| 21 cameras | 28%, 28% | 38%, 33% |

So this repaired single objects, and the total is where it was. One run differs from the next by several
points for each kind: seven clips that came out worse were run twice more with both versions, and there was no
difference between the two.

- **Black lid on black stone.** A line in the stone lies along the edge of the lid. An edge that runs on past
  both corners of a rectangle now counts against it (`past`): 36 pixels off before, 3 now. The label
  shows about a second later there than before.
- **Clear glass.** What is seen through it is the table behind, so it was placed too far away and the label
  drifted off. Where its foot meets the table now says how far it is (`footed`), for things with a rim or a
  neck only. When that is much nearer than the print says, the label no longer turns with the print either
  (`behind`). 166 pixels off before, 20 to 37 now; by eye it stands upright on the glass and goes round with it.
- **Round seats.** They were taken for a barrel. An outline that is an ellipse all round is a flat disc
  (`oval`), and it lies as level as the floor. By eye the label now lies flat and
  stays on the plain one. On the one of metal mesh it stays too, but bows a little towards the end.
- **Mug of dark glass.** Its rim is a little less clean than that of other mugs, and its handle hid that it is
  round. Such a rim now counts too (`near`). It is better but not held: 60 pixels off before, 13 to 57 in eight
  runs now, and by eye the label still slips sideways in most of them.
- The turning label on the glass and the level seat were seen in the video, not in the scores, and repaired after the
  full run. The 51 cups, bottles and chairs with a score were run again with them: 39% good, 25% bad (45%, 27% in the run
  before, 41%, 31% with the version above). A bottle and two cups that came out worse were back at their old
  values when run once more.
- A first version of these repairs made a book and a laptop worse. The full run showed it, and both are
  repaired. That is why all clips were run a second time.

What this way of following cannot hold, and why:

- **Boots, and shoes seen from all round.** The design lies on one side that is flat, bent or round. A shoe is
  curved another way everywhere, and the tapped side turns away. Of the worst four, two slide to another part of the shoe.
- **Cameras with many sides, or tapped at a thin edge.** The outline is the table or several sides at once.
- **Shiny things on a plain ground in the first seconds.** Nothing stays the same from picture to picture, so
  there is no place to hold on to until the room is known.
- **A plain cushion on a stool.** It has no print, and its edges are round. Laying it level with the floor
  was tried and made another chair worse, so it was taken out.

For these the shape of the whole object would have to be measured, not one side of it. More tuning of the
present way does not get there.

### How fast it has to be, 26 December 2026

No physical phone has been tried. The clips were played on a computer (one core of a 2.3 GHz Xeon) that lets go of
every picture that comes while the one before is still being worked on, as the page does. For a slower phone
all times were doubled. How that computer compares with a given phone is an estimate: a recent iPhone is
probably faster, a phone of the middle range about like it, an old one about half as fast or less.

| 8 clips | before: pictures a second | now | before: held | now |
| --- | --- | --- | --- | --- |
| as fast as this computer | 6 to 15 | 10 to 22 | not counted | 6 of 8 |
| half as fast | 2 to 4 | 4 to 11 | 0 of 8 | 5 of 8 |

On the version before, the label did not even show on 7 of the 8 at half speed: the waiting time was
counted in pictures, and a slow phone took many seconds to get there.

- **A faster OpenCV.** Nine tenths of the time went into it. `tools/phone_opencv` builds the same version for
  processors that work on several numbers at once (SIMD). It gives the same answers in about 60% of the time
  and is half as large. Browsers without SIMD get the published file.
- **Long jobs take turns** (`Pace`). Searching for the print, making a key frame and finding the camera again
  no longer come in the same picture, and rest in proportion to what they took. On a fast phone nothing waits.
- **The outline is taken in between pictures** (`took`, `more`). It took half a second in one go, or a whole one on a
  slow phone, and the camera had moved on by then.
- **Waits are counted in time.** `n` and `lost` count thirtieths of a second, not pictures.
- A place that is turned or stretched far from the measured shape, with no mark to bear it out, is not kept
  any more (`nearer` in phone-grip.js). It made a cup's label vanish.

- **The round shape is worked out about 6 times faster** (`roundShape`). It used to take up to 3.7 seconds with nine
  outlines. All beginnings get two rounds and only the six best different ones are finished; the shape is the same to
  within a degree or so. Trying flat sides (`Look.score`) is written out as well. Until the shape is there, a label on
  a cup turns by a guess, so this shows on the first seconds of every walk round something curved.

- **A hint for big swings** (`swung`). On a slow phone a shaking hand moves the picture up to a quarter of its width between
  two pictures, further than corners can be followed. The two pictures are compared at an eighth of their size
  first, and corners and print are looked for from there. Without swings, or on a fast phone, nothing changes.
- **The outline gets more time.** Each part between two pictures lasts about twice as long as the picture took. With
  single parts it took 3 to 6 seconds on a slow phone.

Nine clips were shaken on purpose (swings of 4 to 5 degrees, with blur). Pixels are at a picture width of 1080, of 7 clips without two cups:

| 9 shaken clips | before | now |
| --- | --- | --- |
| as fast as this computer, two runs now | 3 to 10 typical, 5 to 31 at the worst tenth, box not shown | 1 to 4 typical (one cup 12), 1 to 7 at the worst tenth (that cup 20) |
| half as fast: label shown | 3 of 9 | 7 or 8 of 9 |

The other two cups are still a weak spot when shaken, also at full speed. At half speed cups often sit wrong or get lost.

On 20 harder clips the label now holds nearly as well at this computer's own speed as when every picture is
worked on: 30% good against 35%, but 45% bad against 25%.

26 harder steady clips at this computer's speed: 10 good and 12 bad now, 9 and 12 before, so apart from two cameras these
are about the same. A clear glass mug holds in some runs and hangs off its side for about a second in others.

### Every camera picture, 27 December 2026

The page used to show only the pictures the tracker had answered: 12 to 20 a second, with stand-stills of up to a third of
a second. Every label was in its place and the whole still looked bad. Judge the drawing as it plays, not from stills.

- **The design rides along** (`phone-ride.js`). The movement of the object under the design is worked out from each camera
  picture to the next by comparing brightness, which takes 3 to 5 milliseconds here. The last answer is carried along with it, and
  a newer one that differs is made up for over a few pictures. On a book, a bottle and a cup the ride is typically .4 to .9
  pixels a picture (1080 wide) away from what optical flow measures.
- **The tracker is told how far the picture went** (`went`). When it was busy for up to a third of a second in quick movement, it lost its
  corners, and with them the room, at times for seconds. It now looks for them where the ride says. 17 clips, one run each: one cup had the
  room lost 72% of the time without this and never with it, another 9% and never. The other clips are about the same.
- **The outline shows as soon as it is found**, about half a second after the tap, and rides along for a second. It drifts a little on round and
  clear things, so it goes again before that is seen much. (Since 29 December it is looked for in every picture, see below.)
- **A straight start.** A round thing waits until it is known which way it stands, and a clear one until the room has measured its place.
  A flat side is shown as soon as its own marks have agreed with the room for five pictures (cereal box 2.7 to 2.0 seconds after the tap).
  Labels appear 1 to 2.5 seconds after the tap at this computer's speed.
- **Nothing hangs in the air** (`beside`). When two newer outlines in a row have the object well away from the design, it fades out until
  one has it within again. In the clips it has not been needed since the tracker keeps the room; the test covers it.

In the page in an emulated iPhone, with software graphics, 17 to 24 pictures a second were shown. No physical phone has been tried.
Still weak: wine glasses, one plain white mug on a shelf (label a little beside it for moments), a chair seat that slid 25 pixels in one of four runs.

### Locked to the object's own print, 29 December 2026

Next to the recorded version (`scripts/map_video.py`) on the same clips the live label still slipped and shook. The recorded one solves
the whole clip at once and then holds the label to the object's print in every picture. Measured as how far the drawn label moves
against the undrawn object below it over 6 pictures, typical, in pixels of 1080:

| Clip | live, 27 December | live, now | recorded |
|---|---|---|---|
| book | .92 | .48 | .53 |
| cereal box | 1.16 | .52 | .41 |
| wine bottle | 1.17 | .76 | .57 |
| hair oil bottle | 3.45 | 1.19 | 1.35 |
| shoe | 1.7 | 1.08 | .73 |
| chair | 2.2 | 1.59 | 1.07 |
| yellow mug | 2.03 | 1.88 | .42 |
| printed mug | 9.8 | 4.1 | 1.5 |
| laptop | 4.1 | 5.0 | 2.7 |

The last two are read with care: on the mug the number changes by a few pixels from run to run, and on the bright, empty screen flow has little to go by.
There the ride is typically 7.5 pixels from the screen's own four edges at the worst corner. With only the area under the label it was 13.

- **No pull from the background** (`HOLD`, `STIFF`). The ride leaned on how the whole picture moved. An object that is walked around moves
  differently, so the label was pulled along with the background. Now that only counts where there is nothing to see.
- **Compared with some pictures ago** (`lock`). Small errors from picture to picture add up, so the object is also compared with how it looked up to 15
  pictures ago.
- **One smoothing, not two.** `Settle` smoothed the answers in the tracker's rhythm and the ride did so again in the camera's. The first one
  worked against the ride and is gone. On the printed mug that alone more than halved the wander.
- **The rest of the side** (`sideSpots`). Where there is little to see under the design (`PLAIN`), such as a screen or a seat, the tapped side
  around it counts as well. On the chair a passing shadow had dragged the label along by up to 50 pixels.
- **The outline is looked for** (`hug`, `seek`). It is compared with the tapped picture directly, so that it still fits when the camera moved
  while it was being found. When it is not found it is not drawn.
- **A doubtful first place waits** (`seemsRight` in phone-camera.js). In the page, with quick movement right after the tap, the printed mug's label
  came up far too large and beside it. A design is now first shown when the object there looks like what was tapped, or after 2.5 seconds.

Later that day the chair in the page, a plain seat with a shadow passing over it, was run again and again:

- The shadow made the seat look like the side of something round, and the label shrank to a sliver and was gone. A design on
  show on a flat side is now wrapped round something only once that was seen from six sides (`wraps`).
- A plain seat looks the same everywhere, so a wrong first place was not noticed. The whole object is now followed from the tap
  until the design shows, and a place more than a third of the design away from the tapped spot waits (`strays`).
- A few marks on the back of the chair were taken for part of the seat and pulled its place off. Few marks that lie beyond the
  edge and do not agree are left out now.

After that 9 of 9 runs kept the label on the seat, in one of them a little off centre. It shows up to two seconds later in some runs.

The same evening, printed mug, clear glass and the slow start on a plain seat:

- **Printed mug.** The table above compares the label with what lies under it, a blank and shiny patch on that mug. Against the
  print on the whole front of the mug, in the same pictures, it wanders 2.7 pixels over six pictures and the recorded version 2.3. The
  quickest part of the turn could not be measured that way; by eye the label keeps its place next to the lettering there.
- **Clear glass.** What is seen in it is what stands behind, so the ride went the wrong way and every answer put the label back.
  That steady slip is learnt now (`learn`): on a tumbler the worst tenth of the corrections went from 33 to 16 pixels, on opaque things nothing changed.
  The look of a glass says nothing about its place either, so a round shape that the room has measured the same for .4 seconds is
  believed (`STEADY`). An outline that is not found again is not drawn beside the glass any more.
- **Clear mug with a handle.** In the page it was taken for flat and the label lay on the counter. Its rim was a hair too far
  above its foot for the rule that finds one (`near`). In 4 of 4 runs the label is on the glass now. None of 211 other outlines is judged differently.
- **Plain seat.** When the whole object, followed from the tap, agrees in place and size, the label does not wait for the look of the
  seat (`NEAR_BY`). It shows 1.6 to 2.3 seconds after the tap instead of up to 4, right in 8 of 8 runs.

Still weak: on tumblers and clear mugs the label shows only 2.5 to 4 seconds after the tap, and on a wine glass and a small crystal glass
it is hardly seen, because the tapped side has turned away by then. A clear glass has no marks of its own, so its shape has to
come from its outline seen from several sides. No physical phone has been tried.

## Verification

Focused commands:

```
python -m unittest tools.test_phone_static
node --test tools/test_phone_selection.js tools/test_design_studio_engine.js
node tools/test_phone_tracker.js
node tools/test_phone_live.js
node tools/test_phone_look.js
node tools/test_phone_grip.js
node tools/test_phone_panel.js
node tools/test_phone_ride.js
```

`tools/check_phone_camera_browser.js` preserves the earlier frozen-flow regression
fixture. `tools/check_live_camera_browser.js` preserves the earlier continuous
preview fixture. The earlier glass and inspector fixtures retain their historical
layout contracts. Current six-state checks are `tools/check_six_state_ui_browser.js`,
`tools/check_six_state_contrast_browser.js`,
`tools/check_six_state_startup_order_browser.js`, `tools/check_glass_import_browser.js`
and `tools/check_studio_return_browser.js`. Camera and mask fixtures are
manufactured; image imports use actual browser encoders/decoders. These do not
establish real-camera segmentation or physical phone readiness. The tracker test
draws a printed plane and cylinder at known poses and checks where the design lands.
The live room test walks a drawn camera round a plain board, with a usual and a long
lens, exposure steps, a slow phone, and a look away and back. `PHONE_OPENCV` names another OpenCV.js to run
the tracker's tests with, such as `.cache/phone-camera-runtime/v2/opencv-simd.js`.

`tools/check_iphone_camera_debug_browser.js` covers startup callback starvation,
copy failures, geometry changes, raw-video recovery, delayed playback promises,
camera ownership after selection, control overlap and cleanup. Run camera tests
in a foreground browser; compositor callbacks may stop in an occluded window.
`tools/check_phone_glass_dock_browser.js` retains the superseded dock layout
contract, and `tools/check_phone_reference_camera_browser.js` retains the
superseded compact-composer contract. The current camera home and six surfaces
are covered by `tools/check_six_state_ui_browser.js`.
`tools/check_phone_outline_states_browser.js` covers contour visibility,
the design replacing it, empty/rejected masks, paused frames and delayed replies.

`check_phone_camera_browser.js`, `check_live_camera_browser.js`,
`check_glass_camera_browser.js`, `check_phone_glass_dock_browser.js`,
`check_phone_reference_camera_browser.js` and `check_artwork_inspector_browser.js`
describe earlier layouts and do not pass on the current page.

If tapping does not select an object, open Settings and expand
**Camera diagnostics · local only**. Refresh diagnostics to inspect frame
verification, runtime/worker readiness, selection errors and tracker failure
reasons. This disclosure contains no images or device identifiers, is not saved,
and sends no telemetry. A plain object in a plain room may have too little
to follow even when an outline is found;
the page reports that failure instead of enabling an unsupported attachment.

Diagnostics retain at most 32 numeric/state trace entries and a copied snapshot
of the first correspondence failure, including failures while segmentation is
pending. New taps and explicit selection resets clear the previous snapshot.
Stopping the camera, hiding the page or leaving it also clears that snapshot;
use **Copy diagnostics** before ending the session. Clipboard denial reveals
selectable JSON for manual copying. None of this is required for normal use.

Retain the existing design storage reserve. Save regressions can fail with HTTP
507 when disk space is below that reserve; camera processing itself does not
write captured frames to the computer.


## Connection to the tracking workbench

Open **Settings > Tracking pipeline** and pair with the startup token printed by
the local studio server. The token stays in browser memory. Refresh reads the
real workbench status and clip catalog through the existing fixed-loopback,
same-origin bridge. Disconnect, camera cancellation and hiding/leaving the page
abort requests and clear pairing. There is no automatic polling.

The connection distinguishes reachability from execution readiness. It pins
head `27e06a513713232f4ae542d50b8364a3bb319669451448e694bcd335a3fb9311`,
reports an installed head only when one is actually reported, and blocks older
or conflicting model identities. A disabled workbench cannot be described as
execution-ready. Status is an allowlisted metadata projection; server paths and
arbitrary upstream errors are not exposed to the phone.

**Save artwork for workbench** explicitly saves the current generated pattern
recipe and PNG through the existing StudioStore, then creates the existing
manual-import handoff for an optional catalog clip. This is an artwork handoff,
not automatic application to a neural tracking run. Imported raster images use
PNG export instead of a fabricated procedural recipe. Pairing and Refresh send
no artwork; camera frames and masks are never part of these requests.

The new route `/api/studio/tracking-status` requires the existing pairing token
and Host/Origin guards. `/api/studio/tracking-frames` rejects live requests before
reading their bodies. The original `/v1/frames` descriptor/PnP service is not the
trained GoTrack backend and is never selected as a fallback.

At the 2026-10-24 connection check, the real workbench reported nine registered
clips and the correct requested head, but no installed head, a missing Torch
runtime and missing serving admission. The connection catalog runs with
execution disabled. Trained neural sources remain restricted to authenticated
finite recordings. Live use also needs a reviewed frame contract, calibrated
camera, prepared metric geometry, valid initialization and current observed
foreground; this connection does not supply those prerequisites or establish
physical-phone tracking accuracy.

Software checks: `tools/test_phone_pipeline_bridge.py` covers readiness identity,
authentication, sanitization, rejected frame bodies and the bounded read deadline.
`tools/check_phone_pipeline_bridge_browser.js` covers the dialog, explicit
artwork-only handoff, cancellation, invalid-token recovery and raster protection.

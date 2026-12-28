[![GitHub Release](https://img.shields.io/github/release/markfrancisonly/ha-cameralux.svg?style=flat-square)](https://github.com/markfrancisonly/ha-cameralux/releases)
[![License](https://img.shields.io/github/license/markfrancisonly/ha-cameralux.svg?style=flat-square)](https://github.com/markfrancisonly/ha-cameralux/blob/master/LICENSE)
[![hacs](https://img.shields.io/badge/HACS-default-orange.svg?style=flat-square)](https://hacs.xyz)

# Camera Lux

**Camera Lux** is a Home Assistant integration that estimates light levels in lux from camera
snapshots. By default it checks every 30 seconds. You can use the reading to turn lights on as a room
gets dark, for example.

<img width="600"  alt="image" src="https://github.com/user-attachments/assets/5832f3c8-ce1b-46d8-b71a-c6e8137ada0b" />

- Works with a Home Assistant camera that provides snapshots, or with the address of a still image.
- Needs little tuning: choose an algorithm by camera type and set one calibration value.
- Measures the whole picture, or only the part you choose.
- Recognizes infrared night pictures, which show the camera's own light and not the room's.
- Can go unavailable when a reading is outside the range you trust, or when the picture is frozen.

<!-- ha-marketplace:exclude-start -->

## Installation

### Home Assistant Marketplace

[![Open Camera Lux in Home Assistant Marketplace](https://my.home-assistant.io/badges/marketplace_repository.svg)](https://my.home-assistant.io/redirect/marketplace_repository/?owner=markfrancisonly&repository=ha-cameralux&category=integration)

1. Open the button above as a Home Assistant administrator. The Marketplace
   button requires Home Assistant 2026.11 or later.
2. Connect GitHub if prompted, then add **markfrancisonly/ha-cameralux** as a
   custom **Integration** repository and select **Install**.
3. Restart Home Assistant if prompted, then [add a sensor](#add-a-sensor).

You can also use **Settings → Marketplace → Add from link** and paste
`https://github.com/markfrancisonly/ha-cameralux`.

<details>
<summary>HACS or manual installation</summary>

- **HACS** (Home Assistant before 2026.11) — Open **Custom repositories**, add
  `https://github.com/markfrancisonly/ha-cameralux` as an **Integration**,
  then download **Camera Lux**.
- **Manual** — Download `cameralux.zip` from the
  [latest release](https://github.com/markfrancisonly/ha-cameralux/releases/latest) and
  extract it into `config/custom_components/cameralux/`.

Restart Home Assistant, then continue with setup.

</details>

<!-- ha-marketplace:exclude-end -->

## Add a sensor

After restarting, go to **Settings → Devices & services → Add integration → Camera Lux**. Name the
sensor, choose a **Source**, fill in the matching field and save. Repeat this for each sensor.

## Settings

- **Source**: **Camera entity** for a Home Assistant camera that provides snapshots, or **Image URL**
  for a complete `http://` or `https://` address of a still image. Only the selected one is used.
- **Algorithm**: how brightness becomes lux. See [Choosing an algorithm](#choosing-an-algorithm).
  Default: Human brightness.
- **Full-scale lux**: the reading for a pure white image. Raise it to increase all measured readings,
  lower it to decrease them. Default: 1000.
- **Update interval**: seconds between updates, from 5 to 3600. Default: 30.
- **Unavailable below lux** and **Unavailable above lux**: the range you trust. Outside it the sensor is
  unavailable; a reading exactly on a limit is valid. Leave a field blank for no limit.
- **Enable IR detection**, **IR chroma threshold**, **IR algorithm** and **IR fixed lux**: what to do with
  infrared pictures. See [IR mode](#ir-mode). Default: off.
- **Offline when the feed is frozen**: compares two snapshots taken one second apart. If they are
  identical, the picture is stuck or a placeholder, and the sensor is unavailable until it changes.
  Leave this off if your camera caches snapshots or updates them slowly. Default: off.
- **Region of Interest (ROI)**: measures only a part of the picture. See
  [Region of interest](#region-of-interest-roi). Default: off.

## Region of interest (ROI)

The origin **`(0, 0)` is the top-left corner** of the source snapshot received
from your camera entity or image URL. **X increases rightward; Y increases
downward.** Use original snapshot pixels, before resizing.

```text
(0, 0) ----------------------------------------> X
   |        Source snapshot
   |
   |           (x, y) +------------------+
   |                  |                  |
   |                  |   Selected ROI   | height
   |                  |                  |
   |                  +------------------+
   |                         width
   v
   Y
```

On a **1920 × 1080** snapshot, `x=960`, `y=0`, `width=960`, `height=540`
selects the **top-right quarter**.

- Blank X/Y default to `0`.
- Blank or `0` width/height extend to the right/bottom edge.
- Oversized rectangles are clipped; an origin outside the image falls back
  to the whole image with a warning.
- ROI disabled, or all four values at `0`, measures the whole image.

With ROI enabled, **`effective_roi`** shows the rectangle used after a
successful update. ROI limits brightness measurement; IR detection uses the
full frame.

## IR mode

At night, many cameras switch to infrared (IR) and light the scene themselves. The picture then shows
the camera's own light, not the light in the room. Select **Enable IR detection** and choose an
**IR algorithm** for those pictures:

- **Fixed brightness** _(default)_: report **IR fixed lux**, 0 unless you change it. The unavailable
  limits and full-scale lux don't apply to this value.
- **Human brightness**, **Human brightness, highlight-resistant** or **Linear**: measure the picture
  like any other. For cameras whose IR picture still says something about the room.
- **Unavailable**: no reading while the camera is in IR mode.

Leave detection off for cameras without an IR mode, such as tablets and wall panels.

A snapshot counts as IR when its color level, `chroma`, is below **IR chroma threshold** (default 6)
and at least 85% of its pixels are nearly gray. IR pictures usually have a `chroma` of 0 to 4, color
pictures 7 or more. Compare the `chroma` and `ir_detected` attributes by day and at night before you
change the threshold.

## Choosing an algorithm

- **Human brightness** _(default)_: for cameras **with an infrared night mode**, which is most security
  cameras. Readings follow how bright the scene looks. Turn on IR detection with it.
- **Human brightness, highlight-resistant**: the same, but the brightest 5% or so of the pixels are
  ignored. Choose this when sun patches, windows or a lamp in the picture make readings jump.
- **Linear**: for cameras with a **fixed exposure or no infrared mode**, such as tablets, wall panels and
  "color night vision" cameras. It gives lower readings in dim scenes than Human brightness. Leave IR
  detection off.

To calibrate, compare a reading above 0 with a light meter or another sensor and change **Full-scale
lux** in proportion. If Camera Lux shows 50 and the reference shows 100, double it.

## State Attributes

- **`chroma`**: how far the picture is from gray, used to detect IR.
- **`ir_detected`**: `true` when the picture counts as IR. Present when IR detection is on.
- **`avg_luminance`**: average brightness of the measured area, from 0 to 1.
- **`effective_roi`**: the area actually measured, in pixels of the original snapshot. Present when ROI
  is on, after the first successful update.
- **`perceived_luminance`**: `avg_luminance` after the algorithm. Multiplied by full-scale lux it gives the
  reading. `null` while an IR picture is reported as a fixed value or as unavailable.
- **`algorithm`**: the algorithm used for this reading: `human_brightness`, `human_brightness_hr`
  (highlight-resistant), `linear`, or on an IR picture also `fixed` or `unavailable`. Sensors from 1.x
  show their old calculation.
- **`perception_exponent`**: the exponent the algorithm applies.
- **`max_lux`**: the reading for a pure white image.
- **`unavailable_above_lux`** / **`unavailable_below_lux`**: your limits, when set.

## Errors and logging

Camera Lux logs one error when a camera stops providing pictures, and an info message when they
return. To see every failed attempt, set the logger `custom_components.cameralux` to `debug`.

**Check a debug log before you share it.** It can contain the complete image URL, including a camera
password. The normal log never shows the complete URL.

## Upgrading from 1.x

A sensor from 1.x keeps its old brightness calculation until you save its **Options**. Saving applies the
algorithms shown in the form, even if you only change the update interval, and the old calculation
can't be selected again. Check your calibration afterwards.

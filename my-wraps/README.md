# My Model Y Standard (2025+ template) wraps

Copy the whole `Wraps/` folder to the root of a USB drive (exFAT, FAT32,
ext3 or ext4), or upload single PNGs in the Tesla app under
Creations → Wrap → Upload. Apply them in Toybox → Paint Shop → Wrap.

| File | What it is |
|---|---|
| `Wraps/Panel_Map.png` | Calibration map: every panel colored and numbered, arrows show image-up |
| `Wraps/Wasteland_V8.png` | Weathered matte-black desert war car with hot-rod flames, rust and dust |
| `Wraps/Zombie_Sled.png` | BC-plate sunset and snowy mountains, bobsled stripes, race roundel, zombie handprints |
| `Wraps/Witness_Me.png` | Desert war car v2: guitarist mural with flamethrower, WITNESS ME, hood skull, war grin, chrome mirrors |
| `Wraps/Mark_XXVII.png` | Red-and-gold armor: gold faceplate front, glowing chest reactor, gold lower plates, MARK XXVII |

## Previews

`previews/*_preview.png` show each wrap projected onto the official
Model Y Standard picture (front-left and front-right 3/4 views) plus a
flat sketch of the liftgate and rear bumper. The projection uses control
points placed by hand, so treat it as a close approximation of what the
car shows.

## Regenerate

```bash
pip install numpy pillow scipy
python3 tools/panel_map.py modely-2025-base/template.png my-wraps/Wraps/Panel_Map.png
python3 tools/design_wasteland.py
python3 tools/design_snow_sled.py
python3 tools/design_witness_me.py
python3 tools/design_mark_27.py
python3 tools/preview.py my-wraps/Wraps/Zombie_Sled.png my-wraps/previews/Zombie_Sled_preview.png "Zombie Sled"
```

Panel names and directions used by the design scripts are in
`tools/modely_2025_base.py`.

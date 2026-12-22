# My Model Y Standard (2025+ template) wraps

Copy the whole `Wraps/` folder to the root of a USB drive (exFAT, FAT32,
ext3 or ext4), or upload single PNGs in the Tesla app under
Creations → Wrap → Upload. Apply them in Toybox → Paint Shop → Wrap.

| File | What it is |
|---|---|
| `Wraps/Panel_Map.png` | Calibration map: every panel colored and numbered, arrows show image-up |
| `Wraps/Wasteland_V8.png` | Weathered matte-black desert war car with hot-rod flames, rust and dust |
| `Wraps/Zombie_Sled.png` | BC-plate sunset and snowy mountains, bobsled stripes, race roundel, zombie handprints |

## Regenerate

```bash
pip install numpy pillow scipy
python3 tools/panel_map.py modely-2025-base/template.png my-wraps/Wraps/Panel_Map.png
python3 tools/design_wasteland.py
python3 tools/design_snow_sled.py
```

Panel names and directions used by the design scripts are in
`tools/modely_2025_base.py`.

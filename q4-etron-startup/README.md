# Q4 e-tron startup screen

A 9-second startup film for the centre screen of a 2022 Audi Q4 e-tron S line. It follows a custom RS7 boot animation shot for shot, with the Q4 in its place:

1. The four rings catch the light in the dark.
2. The camera pulls back over the battery as it lights up.
3. The bodywork forms over it.
4. The car sits in the rain on a wet floor while the camera swings round to its side.
5. The driver's door opens (right-hand drive).
6. The camera goes in past the wheel to the MMI, which wakes into the home screen.

## Files

| Car's screen | Video | Android boot animation |
| --- | --- | --- |
| 11.6-inch | `out/q4-etron-startup_11.6in_1764x824.mp4` | `out/bootanimation_11.6in_1764x824.zip` |
| 10.1-inch | `out/q4-etron-startup_10.1in_1540x720.mp4` | `out/bootanimation_10.1in_1540x720.zip` |

The 10.1-inch screen was standard on the 2022 S line in the UK; the 11.6-inch one was an option. These are the screens on cars built before the 2026 facelift. The facelifted car has a 12.8-inch screen. No published pixel size for it turned up, so there is no file for it yet.

## Getting it onto the car

**No supported way to replace the car's own Audi logo at start-up turned up.** The RS7 in the original clip uses Audi's older MIB2 High system, which hobbyist tools can modify. The Q4 e-tron uses the newer MIB3. The best-known of those tools, M.I.B., [says it doesn't support MIB3](https://github.com/Mr-MIBonk/M.I.B._More-Incredible-Bash/wiki/About-M.I.B), and [MIB Vault](https://mibvault.com/logo-maker) found no reliable install method for it either. Be wary of anyone offering to flash it.

**The workable route is an Android "AI box"** (Carlinkit, Ottocast and similar). It plugs into the car's USB port and runs Android on the factory screen through CarPlay, and it has a boot animation of its own. The film plays when the box starts, after Audi's own logo.

These steps are for the Carlinkit TBox Ambient, Plus and Ultra 1. They come from an excerpt of [this guide](https://aiboxfix.com/how-to/change-boot-animation-carlinkit-box), so read the full page before you start:

1. Take the zip for your screen size and rename it to exactly `bootanimation.zip`. Don't unzip it.
2. Copy it to the top level of a microSD card formatted as FAT32 (32 GB or smaller).
3. Start the box, wait until it is running, then insert the card. A card that is already in when the box starts does nothing.
4. Give it a few seconds, then restart the box.

Other boxes differ, so check before buying that the box accepts a custom boot animation and works with the type of CarPlay in your car.

**The files have not been tried on a real car or box.** They follow the standard Android boot-animation layout, and `src/package.py` checks that every time it builds them. If a box shows the picture stretched or cropped, it is running at a different resolution from the screen. Build a version for the resolution it reports, for example `./build.sh --size 1920x720`.

## Accuracy

The car, battery platform and cabin are original 3D models.

- **Body:** measured from Audi's published dimension drawing (March 2021). Laid over that drawing from the side, front, rear and top, the outline, windows, doors, lamps, grille and wheel arches line up. The curves between the drawn lines were judged by eye, so expect small differences from the real car.
- **S line front, sill strips and badges:** traced from Audi's 2021 press photos of the S line.
- **Headlamps:** the light pattern is the one on Audi's press car. A car with the standard LED headlights looks simpler inside the lamp.
- **Wheels:** the standard 20-inch S line wheel, measured from a photo of a used UK car.
- **Dashboard, steering wheel, dials and home screen:** redrawn by eye from photos of two used UK S lines, so proportions are close but not measured. The clock is left out because a recorded film would show the wrong time.
- **Assumed, not known:** the SUV body rather than the Sportback, right-hand drive and UK standard wheels. The car is confirmed black; the film uses Audi's Mythos Black.

To change the paint, set `Q4_PAINT` when building. The choices are `mythos_black`, `glacier_white`, `typhoon_grey`, `floret_silver`, `geyser_blue`, `navarra_blue`, `aurora_violet` and `stone_grey`. The shades are matched by eye.

```bash
WORK=build-white Q4_PAINT=glacier_white ./build.sh
```

## Rebuilding

```bash
pip install -r requirements.txt
```

```bash
./build.sh
```

This needs `ffmpeg` and `curl`, and takes about an hour and a quarter on four CPU cores.

Timing, camera path and lighting are all in `src/timeline.py`; colours and materials are in `src/scene.py`. Lettering uses Archivo (SIL Open Font License), downloaded during the build.

Audi, the four rings and e-tron are trademarks of Audi AG. This is a personal project and is not affiliated with Audi.

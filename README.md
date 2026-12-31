# Tron Legacy

An unofficial fan-made 3D bike game for the browser. Eight riders fight across a black glass arena on three levels, firing short walls of light behind their bikes. Make a rival hit yours and be the last one riding. There is also a three-lap race along a rain-soaked coast road.

**Play it here: [tinytrex02.github.io/tron-legacy](https://tinytrex02.github.io/tron-legacy/)** (best on a computer, with touch buttons on phones, nothing to install)

![An amber rider chases a rival across the glass arena, both leaving glowing walls of light](docs/screenshot.jpg)

| | |
| --- | --- |
| ![Two riders underground, one leaving a red wall and the other an amber one](docs/underground.jpg) **Underground.** An amber hall with pillars to weave around. | ![A rider climbing a wide curved ramp towards the upper deck](docs/ramp.jpg) **Upper deck.** Climb a ramp, then drop off the edge. |
| ![A rider crossing the underground hall towards a curved ramp that leads back up](docs/way-out.jpg) **Three levels.** Ramps link the hall, the main floor and the deck. | ![A rider on a wet coast road at dusk under strings of lanterns](docs/coast.jpg) **Coast race.** Eight riders, three laps, one wet road. |

## Controls

| Action | Keyboard | Gamepad | Phone |
| --- | --- | --- | --- |
| Lean | Left / right arrows, or A / D | Left stick | Left / Right |
| Throttle | Up arrow or W | Right trigger | Automatic |
| Brake | Down arrow or S | Left trigger | |
| Boost | Space | Bottom face button | Boost |
| Light wall (arena) | F or K | Top face button | Wall |
| Hop (arena) | E or J | Left face button | Hop |
| Slide | Shift | Right bumper or right face button | Slide |
| Change camera | C | | |
| Pause | P or Esc | | Pause |
| Sound on or off | M | | |

## How it works

- **Light walls:** a wall runs for three seconds, then takes five to recharge. Touch any wall, even your own, and you are out.
- **Knockouts:** catch a rival with your wall and it recharges at once.
- **Sudden death:** after 20 seconds, walls start to run longer and recharge faster.
- **No circling:** keep turning in circles and your bike burns out.
- **Boost:** bikes cruise at about 115 km/h and reach about 210 on boost. Ride close to a rival's wall to fill the bar faster.
- **Winning:** the last rider left takes the round. The first to three rounds wins the match.
- **Coast race:** slide through corners, follow other riders closely and collect lanterns to charge your boost.

Rivals can be easy, fast or fierce, and graphics can be high, medium or low. Settings, arena wins and your best lap are saved in the browser.

## Run locally

The game is one HTML file and a folder of assets, with no build step. Serve the folder and open it in a browser:

```sh
git clone https://github.com/TinyTrex02/tron-legacy.git
cd tron-legacy
python3 -m http.server 8000
```

Then go to http://localhost:8000. You need a browser with WebGL 2, and you need to be online because Three.js and the font load from CDNs.

## Code

| File | Purpose |
| --- | --- |
| `index.html` | The whole game: 3D world, bikes, rules, rivals, sound and menus |
| `assets/` | Packed materials, skies and the bike and rider model (about 7 MB) |
| `tools/sculpt.py` | Blender script that sculpts the bike and rider from `bike.json.gz` |
| `tools/pack.py` | Packs the original materials and skies into `assets/` |
| `docs/` | Pictures for this page |

## Credits

- [Three.js](https://threejs.org/) for 3D rendering
- [Poly Haven](https://polyhaven.com/) for the scanned materials and skies, all CC0: [Clean Asphalt](https://polyhaven.com/a/clean_asphalt), [Granite Tile 04](https://polyhaven.com/a/granite_tile_04), [Concrete Wall 008](https://polyhaven.com/a/concrete_wall_008), [Marble Cliff 01](https://polyhaven.com/a/marble_cliff_01), [Fabric Leather 02](https://polyhaven.com/a/fabric_leather_02), [Belfast Sunset](https://polyhaven.com/a/belfast_sunset_puresky) and [Qwantani Dusk 2](https://polyhaven.com/a/qwantani_dusk_2_puresky)
- [Barlow Condensed](https://fonts.google.com/specimen/Barlow+Condensed) from Google Fonts
- The arena's look is inspired by *Tron: Legacy*. The bikes, arena and music are original, and this fan project is not connected to Disney or the film.

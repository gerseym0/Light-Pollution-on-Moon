# Light Pollution on the Moon

What could the Moon look like from Earth if 400,000 people lived there?

This project is a Python model of hypothetical lunar settlements. It uses NASA and JAXA orbital data to find places where people could live and work, grows a network of settlements and roads, gives every lamp a brightness and a colour, and renders the Moon with its city lights on the night side.

It is a scenario, not a forecast. The images are computed from data and physics; no image-generation model is used.

## The frames

| Frame | Moment | Seen from | Moon phase |
|---|---|---|---|
| `phase_10` | 11 March 2160, 18:41 local time | Kyiv | 12 % |
| `phase_40` | 2 April 2161, 19:18 local time | Kyiv | 39 % |

A full Moon is all daylight, so city lights can only be seen on the night side of a crescent. That side is lit by earthshine, sunlight reflected from the Earth.

**What the lights are**

- Warm dots: homes. There are 4,454 settlements, from 10 to about 44,500 people.
- Whiter dots: industry, plants and landing pads.
- Chains of dots: masts and villages along roads and power lines.
- Round glows: helium-3 fields, where robotic harvesters work around a base.

## What is real and what is not

- **Measured:** terrain, surface reflectance and colour, titanium and iron content, polar ice stability, sunlight at the poles, positions of the Earth, Moon and Sun.
- **Modelled:** where settlements appear, their sizes, the road network, the brightness of the lights, earthshine.
- **Assumed:** 400,000 people and a water cycle that is 99.9 % closed. In the population model water allows this many people in 47 % of the runs; among those runs the median year is 2162.
- **Artistic choices:**
  - The lights are 10,000 times brighter than the model gives and are shown on a logarithmic scale.
  - Small settlements are lifted, the largest ones are dimmed, and road masts get another factor of 10.
  - Headlights and small stations on the roads are not shown.
  - The sunlit part and the night side are exposed separately, as in HDR photographs of the Moon.
  - The mineral colours of the sunlit part are enhanced 3 times: blue for titanium-rich lava plains, orange for highlands and titanium-poor plains.

Every number is stored in `config/*.yaml` with its value, unit and source. Tags like `D-066` refer to entries in a private decision log.

## How it works

| Stage | What it does |
|---|---|
| `inventory` | checks the source files |
| `harmonize` | puts all maps on common grids |
| `derive` | slope, open sky, Earth visibility, helium-3, shelters |
| `suitability` | scores every place for housing, mining, energy and landing |
| `sites`, `growth` | places the first bases and grows industry |
| `timeline` | estimates the year and the population limit set by water |
| `settlements` | places settlements and routes roads over the terrain |
| `emission` | turns power use into individual lamps |
| `render` | ray-traces the Moon and adds sunlight, earthshine and lights |
| `sensitivity`, `validation` | test how stable the result is and compare it with sites from other studies |

## Running it

Tested with Python 3.13 on Windows 10.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.lock.txt
python run.py harmonize derive suitability sites growth timeline settlements emission render --grid full
```

The source data (about 86 GB) are not in the repository. Download them from the providers below into `data/raw`; the expected paths are listed in `config/layers.yaml`. The full run takes about two hours on the author's computer. The frames are written to `data/out/full/phase_10` and `data/out/full/phase_40`.

## Data

| Data | Source |
|---|---|
| Terrain | SLDEM2015 (LRO LOLA + Kaguya), [Barker et al. 2016](https://doi.org/10.1016/j.icarus.2015.07.039); LOLA polar maps, [Smith et al. 2017](https://doi.org/10.1016/j.icarus.2016.06.006) |
| Reflectance and photometry | LROC WAC, [Sato et al. 2014](https://doi.org/10.1002/2013JE004580) |
| Titanium | LROC WAC, [Sato et al. 2017](https://doi.org/10.1016/j.icarus.2017.06.013) |
| Iron and surface maturity | Kaguya Multiband Imager, [Lemelin et al. 2015](https://doi.org/10.1002/2014JE004778) |
| Polar illumination | LOLA, [Mazarico et al. 2011](https://doi.org/10.1016/j.icarus.2010.10.030) |
| Temperature, rocks and ice | LRO Diviner, [Williams et al. 2017](https://doi.org/10.1016/j.icarus.2016.08.012), [Bandfield et al. 2011](https://doi.org/10.1029/2011JE003866), [Paige et al. 2010](https://doi.org/10.1126/science.1187726) |
| Geology | [USGS Unified Geologic Map of the Moon](https://astrogeology.usgs.gov/search/map/Moon/Geology/Unified_Geologic_Map_of_the_Moon) |
| Pits and lava tubes | LROC pit atlas, [Wagner & Robinson 2021](https://www.hou.usra.edu/meetings/lpsc2021/pdf/2530.pdf); [Losarcos & Dombard 2026](https://doi.org/10.5281/zenodo.20516852) |
| Positions of the Earth, Moon and Sun | JPL DE440, [Park et al. 2021](https://doi.org/10.3847/1538-3881/abd414), read with NAIF SPICE |

Credits: NASA/GSFC/Arizona State University (LROC), NASA LRO LOLA and Diviner teams, ©JAXA/SELENE (Kaguya), USGS Astrogeology, NASA/JPL NAIF.

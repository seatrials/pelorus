# Where the Gulf Islands come from

**Not for navigation.** This is a training ground, not a chart.

`pelorus/data/gulf_islands.npz` covers 48.61 to 49.04 N, 123.74 to 123.01 W. `tools/build_gulf_islands.py`
builds it from these sources:

| what | source | terms |
|---|---|---|
| coast and land heights, 30 m | [Copernicus GLO-30 DEM](https://registry.opendata.aws/copernicus-dem/) and its water mask | free with attribution: © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by the European Union and ESA; all rights reserved |
| depths, about 90 m | NOAA NCEI [British Columbia 3 arc-second DEM](https://www.ncei.noaa.gov/products/coastal-elevation-models) | public domain; "not to be used for navigation" |
| lights, lit buoys and fog signals | Canadian Coast Guard, [List of Lights, Buoys and Fog Signals, Pacific Coast 2026](https://www.notmar.gc.ca/publications/list-lights/pac/pacvolumee.pdf) | Crown copyright; positions and characteristics are used here. **Check the terms before making this repo public** |
| tidal streams, hourly | UBC [SalishSeaCast](https://salishsea.eos.ubc.ca/erddap/), surface currents for 2024-06-05 | Apache 2.0; cite Soontiens et al. (2016) and Soontiens & Allen (2017) |
| magnetic variation | World Magnetic Model 2025: 15.3° E | public domain |

## What is approximate

- **Streams are too weak in the narrowest passes.** The model's grid is about 500 m, so it gives Active Pass about
  1 m/s where the real peak is several times that. `current_scale` multiplies the stream.
- **The water level is fixed.** The streams follow the tide; the depth does not.
- **Depths near the shore are smoothed.** The 90 m depths were fitted inside the 30 m coast, so small rocks are missing.
- **Land heights include trees**, which is what you see from a boat. Summits read a few metres high.
- **Unlit buoys and beacons are missing**, and so are American lights: the Canadian list has neither.
- **Flash lengths are typical**, not each light's own. Periods, colours and groupings are from the list.
- One day of streams (large tides, the day before a new moon) is used, starting at a random hour.

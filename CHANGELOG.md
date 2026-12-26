# Changelog

This page lists changes to the BB-DOP weather maps that ESPR runs. Brightband made the BB-DOP model.
The weather dashboard shows this page without the lines that start with "Technical".

## 2026-12-26

### Forecasts wait their turn

Our computers also do other work. A new forecast now waits until a running job is fully done.
Some map updates can come later than before, or skip an hour.

- Technical: The scheduler now reads the job queue, not only the current GPU load.

### Easier for others to run

The maps do not change. We renamed the program that makes each forecast, because it now runs all day and not only at night.
We also moved the parts that fit only our own computers out of the public code. Other people can now set it up more easily.

- Technical: `bbdop-live` replaces `bbdop-overnight`. `live_forecast.py` replaces `overnight.py`.
- Technical: `instance/site.json` now takes `model_data_root`, `enter`, `owner` and `gpu_gate`. It no longer takes `container`.

## 2026-12-25

### The code is now public

Anyone can now read the code that makes these maps. It is on GitHub, next to Brightband's own code for the model.

- Technical: The fork is [aaTman/bb-pop](https://github.com/aaTman/bb-pop). Our code is in `live/`. Brightband's code has no changes.

### Rain and moisture maps learned from a full year

The rain map and the map of moisture in the air now learn from all of 2025. Before, they learned from six days in July.
The rain map no longer shows light rain over most of the country.
In one check against radar, the old map showed rain over 72% of the area and the new one over 41%. Radar showed 20%.
The map still shows too much light rain. Use it to see broad patterns, not to plan around a shower.

- Technical: The linear probes for `TCWV` and `PRECIP_RATE` train on 365 daily starts from Brightband's archive.
- Technical: On nine starts in 2026, the day-one error fell from 2.86 to 2.17 kg/m² and from 0.244 to 0.229 mm/h.
- Technical: Day-one hits at 1 mm/h fell from 6,693 to 6,459 of 18,876 cells.

### Air pressure and upper-air maps fixed

The first maps on December 25 had wrong air pressure, mostly over mountains and coasts.
The model did not know the true height of the ground. Now it does.
The maps of the air about 5.5 km (18,000 feet) up were also off, because we did not prepare the weather reports correctly.
Both maps are now much closer to the main US forecast model, the GFS.
The upper-air heights are still a little too high.

- Technical: Surface fields decode at 0.25° GFS terrain. Fields over water use the marine decoder.
- Technical: Live gridding now averages reports, applies quality marks, removes virtual temperature and reads all channels.
- Technical: ATMS data and many more satellite winds now enter the model.
- Technical: At 06 UTC on December 25, the mean difference from GFS fell from 9.6 to 1.6 hPa for station pressure.
- Technical: At the same time, the 500 hPa height difference fell from 22.5 to 12.8 m. The newer run had two more hours of data.

### Forecasts wait for weather balloons

Weather balloons go up twice a day. The forecasts at those hours now wait about 30 more minutes to include them.

- Technical: The 00 and 12 UTC cycles start 75 minutes after the hour. Other cycles start after 45 minutes.

### Sea temperatures and satellite data corrected

We fixed mistakes in how the forecast read sea temperatures and some satellite measurements.
In a test on seven forecasts, temperatures improved a little. Dew points, a measure of moisture, got a little worse.

- Technical: Over hours 3 to 10, the temperature error fell from 2.09 to 1.97 °C. The dew point error rose from 2.03 to 2.25 °C.

## 2026-12-24

### More maps to explore

You can now see humidity, wind, air pressure, sea temperature, moisture, rain and satellite-style images.
The temperature map marks the freezing line. Point at the map to read a value, in metric or US units.

- Technical: The fields store holds 17 variables on a 0.25° grid. The dashboard shows 16 layers.
- Technical: Total column water vapor and precipitation rate come from linear probes on the model state.

### Hourly forecasts begin

The dashboard now shows a live forecast for the lower 48 states. It covers each hour from 3 hours to 4 days ahead.
A new forecast starts about once an hour. It can be late when the computer is busy with other work.

- Technical: BB-DOP advances in 16 steps of six hours. The decoder reads the model states around each hour.
- Technical: The inputs come from public NOAA observation files.

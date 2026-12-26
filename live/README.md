# BBDOP Local Server Instance

## Human Summary

*(Draft for human review and approval.)*

This project runs Brightband forecasts on a separate GPU machine.
The map shows hourly BB-DOP fields from hour 3 through hour 96 over the contiguous United States.
The live rain and water vapor estimates use a full year of training.
The rain layer still shows light rain over too large an area.
Delayed observations and busy GPUs can delay a map update.

## Live forecast

Open the [BB-DOP map](https://weather.espr.ai/bbdop).
Select a field and a unit system.
Move the pointer over the map to read the nearest grid value.
The temperature legend marks freezing at 0 °C or 32 °F.
The shaded map blends nearby grid values before it applies the color bands.

The timer checks every five minutes.
Each cycle starts with the latest whole UTC hour at least 45 minutes old.
The 00 and 12 UTC cycles wait 75 minutes, because NOAA posts the balloon reports about 65 minutes after the hour.
The software prepares NOAA observations and waits if another job uses the GPUs.
The model advances the global atmosphere in 16 steps of six hours each.
It uses the surrounding model states to calculate the fields at each hour.
The first output is at hour 3. The last output is at hour 96.

The viewer reads `instance/forecasts/latest/fields_conus_0.25deg.zarr`.
Each of the 94 times has a 105 by 237 grid with 0.25° spacing.
Each data chunk holds one map for one time and one member.
The map uses 17 stored fields to show 16 layers.
It combines each pair of wind components and calculates relative humidity from temperature and dew point.
The [humidity formula](https://climate.ucdavis.edu/AOSSReference.pdf#page=8) uses saturation vapor pressure over water.

| Layer group | Available fields |
| --- | --- |
| Surface | Air temperature, dew point, relative humidity, 10 m wind, station pressure and sea-level pressure |
| Ocean and satellite | Sea temperature over water and synthetic GOES infrared and water vapor images |
| Upper air | 850 hPa temperature, 850 and 700 hPa dew points, 500 hPa height and 250 hPa wind |
| Experimental | Total column water vapor and six-hour mean precipitation rate |

## Changelog

[CHANGELOG.md](../CHANGELOG.md) lists each change. Add an entry when a change affects the maps.
Write the main text for readers with no weather training. Start each expert detail with `- Technical:`.
Run `scripts/export_fork.sh` after a release to copy the code and changelog to the public fork.
The dashboard shows the main text under **What's new** and leaves out the technical lines.

## Training and limits

A linear probe uses 512 model values at a grid point and one constant to estimate one field.
These probes use BB-DOP only.
The native grid spacing for the probes is 1.5°. Smaller display cells do not add detail to these estimates.
The precipitation rate estimates the mean over six hours centered on the selected hour.
Do not sum six overlapping estimates as independent hourly totals.

The live probes use 365 daily starts from 2025. The next section gives the method.
The [saved scores](assets/probes/metrics.json) cover nine starts in 2026 that the training did not use.
Each forecast day includes four six-hour steps, ending at 24, 48, 72 or 96 hours.
The table gives the root mean square error against ERA5 on the native grid. Smaller values mean less error.
The old probes used six days from July 2025. They are in git at commit `a12a2aa`.

| Test period | Water vapor, old (kg/m²) | Water vapor, live (kg/m²) | Rain, old (mm/h) | Rain, live (mm/h) |
| --- | ---: | ---: | ---: | ---: |
| Day 1 | 2.86 | 2.17 | 0.244 | 0.229 |
| Day 2 | 3.37 | 2.76 | 0.257 | 0.243 |
| Day 3 | 3.98 | 3.42 | 0.282 | 0.268 |
| Day 4 | 4.67 | 4.12 | 0.303 | 0.286 |

On day one, ERA5 reached 1 mm/h in 18,876 cells. The old rain probe found 6,693 of them. The live probe finds 6,459.

We also compared both probes with radar for one forecast from 00 UTC on December 25, 2026.
The six-hour window was centered on 06 UTC and covered 592 cells over the contiguous United States.
Radar showed at least 0.1 mm/h in 20% of the cells. The old probe showed 72% and the live probe showed 41%.
The live probe found 37 of the 58 radar cells with at least 1 mm/h. The old probe found 34.
One day does not establish long-term accuracy.

### Annual training

The default trainer uses 365 daily starts and 1,460 distinct six-hour times in 2025.
Each start supplies hours 0, 6, 12 and 18.
The trainer draws 2,048 grid cells for each field at each time.
It holds out one calendar month at a time to select the regression settings.
Rain targets average six hours over each 1.5° cell. Water vapor targets use the cell centre.

The test uses the seventh day of each month from January through September 2026.
Each test compares the new and live weights on the same ERA5 targets through hour 96.
Check the errors, the area with rain above 0.1 mm/h and the number of hits at 1 mm/h.
Check live forecasts against gauges and radar before changing the map.
The [Brightband examples](https://www.brightband.com/open-science/bb-pop#new-observation-types) use different data.
Their reference data include ground stations and IMERG satellite rain estimates.

The first command needs public ERA5 data only.
The second needs access to [Brightband's archive](https://app.earthmover.io/marketplace/brightband/bb-pop-inputs-gridded-global-observations).
Use an Arraylake login or an `ARRAYLAKE_TOKEN` in the environment.
Run the GPU step when no other job uses the GPUs.

```bash
uv run bbdop-train-probes build-targets
uv run bbdop-train-probes build-obs
uv run bbdop-train-probes latents --gpus 0,1,2,3
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 uv run bbdop-train-probes fit
```

The trainer saves monthly reference maps in `instance/probe_annual/targets/`.
It saves new weights and scores in `instance/probe_annual/candidates/`.
The scheduled forecast reads only `assets/probes/`. Copy accepted candidates there.
The observation copy uses 50 GB and the model states use 96 GB. The GPU step takes about 35 minutes on four GPUs.
For a short test, add `--smoke` before each command name except `build-targets`. Skip that step.
The short test keeps the July dates and original point targets. It uses the current input corrections.

### December 24 forecast check

Seven runs started from 07 through 13 UTC on December 24, 2026.
We replayed the same files after correcting sea temperatures and satellite flags.
We matched the nearest map point to surface reports within ten minutes of each forecast hour.
The reference forecast holds the temperature from one hour before the start constant.
Locations can occur many times. One day cannot establish long-term accuracy.

| Mean absolute error | Original | Replay |
| --- | ---: | ---: |
| Temperature, hour 3 | 2.55 °C | 2.23 °C |
| Temperature, hour 6 | 1.88 °C | 1.83 °C |
| Temperature, hours 3 to 10 | 2.09 °C | 1.97 °C |
| Dew point, hours 3 to 10 | 2.03 °C | 2.25 °C |

For the 12 and 13 UTC runs, we also checked the six-hour rain forecast.
We averaged [NOAA MRMS Pass 2](https://www.nssl.noaa.gov/projects/mrms/operational/tables.php) estimates over each model cell.
Each hour needed at least 90% coverage. The six-hour windows overlap.
MRMS reached 1 mm/h in 148 of 1,424 comparisons.
Both forecast versions reached that rate in only two comparisons.
At 0.1 mm/h, MRMS covered 25% of the sample. The original covered 53% and the replay covered 61%.

### December 25 pressure and height check

Surface pressure and 500 hPa height were wrong in the first December 25 maps.
The surface decoder did not receive the ground height. It used a coarse 1.5° terrain instead.
The live input files also differed from the data that trained the model.
They kept one report per cell instead of the average, and they used virtual temperatures and failed reports.
They also missed most satellite sounder channels, many satellite winds and all ATMS data.

The live code now corrects these inputs. It decodes surface fields at `assets/terrain_conus_0.25deg.zarr`.
Over water, it uses the marine decoder for temperature, dew point, wind and station pressure.

This table compares two served runs with the 00 UTC GFS forecast at the same hour.
The 03 UTC run also had two more hours of data. GFS is a forecast, not an observation.

| Mean absolute difference from GFS | 01 UTC run, old code | 03 UTC run, new code |
| --- | ---: | ---: |
| Station pressure, December 25 at 06 UTC | 9.6 hPa | 1.6 hPa |
| Station pressure, December 28 at 00 UTC | 10.3 hPa | 1.7 hPa |
| Sea-level pressure, December 25 at 06 UTC | 3.0 hPa | 1.7 hPa |
| Sea-level pressure, December 28 at 00 UTC | 4.5 hPa | 2.0 hPa |
| 500 hPa height, December 25 at 06 UTC | 22.5 m | 12.8 m |
| 500 hPa height, December 28 at 00 UTC | 46.3 m | 20.3 m |
| 2 m temperature, December 25 at 06 UTC | 2.2 °C | 1.6 °C |
| 2 m temperature, December 28 at 00 UTC | 3.5 °C | 2.0 °C |

The new 500 hPa heights are still about 8 to 13 m higher than GFS through December 28.
The live inputs still omit most aircraft reports and all GOES, Meteosat SEVIRI, GNSS-RO, ASCAT, CrIS and IASI data.
The live rain and water vapor estimates used Brightband's complete inputs for training.

## Instance Layout

The upstream Brightband inference library lives in the [top directory](..) of this fork. Local instance helpers live in [`src/bbdop`](src/bbdop):

- [`instance.py`](src/bbdop/instance.py): Sets `BBPOP_WEIGHTS`, `BBPOP_CACHE`, `HF_HOME`, and `BBPOP_OBS` inside `./instance/`.
- [`regional.py`](src/bbdop/regional.py): Decodes latent states onto regional regular grids (such as CONUS at 0.25 degrees) as `xarray.Dataset` objects.
- [`probe.py`](src/bbdop/probe.py): Fits L2-regularized linear probes on 512-channel latent states to predict new target variables.
- [`multigpu.py`](src/bbdop/multigpu.py): Splits ensemble members across GPUs. Each member keeps its global noise stream.
- [`lambda_run.py`](src/bbdop/lambda_run.py): Provides `bbdop-lambda`, a one-shot runner that takes the GPUs, runs the forecast over SSH, and releases them.
- [`bufr_extract.py`](src/bbdop/bufr_extract.py): Extracts prepbufr, radiance, and wind reports in the isolated pixi environment.
- [`live_nomads.py`](src/bbdop/live_nomads.py): Downloads NCEP NOMADS BUFR files and grids them into 15 Zarr v3 observation stores.
- [`gpu_gate.py`](src/bbdop/gpu_gate.py): Lets a local module share the GPUs with other jobs.
- [`live_forecast.py`](src/bbdop/live_forecast.py): Stages live observations, checks GPU availability, runs 96-hour hourly forecasts, and updates `latest`.
- [`cli.py`](src/bbdop/cli.py): Provides the `bbdop-instance` command-line tool.

Runtime weights, caches, observation stores, and forecast Zarr outputs stay isolated under `./instance/` (ignored by git):

- `instance/weights/bb-dop.pt` and `instance/weights/bb-pop.pt`
- `instance/obs/demo/<product>.zarr` (15 observation products for `2026-08-07T00`)
- `instance/forecasts/` (saved `latents.pt` files and decoded Zarr datasets)

## Usage

Put the settings of your GPU machine in `instance/site.json`. Git ignores this file.

```json
{"ssh_host": "gpu-host", "data_root": "/srv/bbdop-data", "model_data_root": "/srv/bbdop-data"}
```

The GPU machine needs a copy of this project in `/opt/bbdop`.
You can add these settings:

- `enter`: The command prefix for a container, such as `docker exec -i model`. Then set `model_data_root` to the data directory inside the container.
- `owner`: The file owner (`user:group`) for copied observations.
- `gpu_gate`: A Python module that shares the GPUs with other jobs. [`gpu_gate.py`](src/bbdop/gpu_gate.py) shows the three functions that it needs.

You can run `bbdop-instance` on one machine without these settings.

Check local instance status:

```bash
uv run bbdop-instance --root ./instance status
```

Provision or refresh model checkpoints and demo observation stores:

```bash
uv run bbdop-instance --root ./instance provision
```

Run a deterministic BB-DOP CONUS 0.25-degree forecast:

```bash
uv run bbdop-instance --root ./instance forecast --model bb-dop --steps 2 --region conus --resolution 0.25
```

Run a probabilistic BB-POP ensemble forecast over CONUS at 0.25 degrees:

```bash
uv run bbdop-instance --root ./instance forecast --model bb-pop --members 4 --steps 2 --region conus --resolution 0.25
```

Run a BB-POP ensemble on four GPUs. The default `--chunk 2` uses about 17 GB on a 24 GB RTX 3090. Upstream uses 4 for 40 to 80 GB cards. `--stagger` sets the seconds between worker starts:

```bash
uv run bbdop-instance --root ./instance forecast --model bb-pop --members 8 --gpus 0,1,2,3 --chunk 2 --stagger 3
```

Run a one-shot forecast from another machine. The command runs the forecast over SSH. If you set `gpu_gate`, it stops when another job uses the GPUs and releases them at the end. Add `--keep-warm` to keep the GPUs:

```bash
uv run bbdop-lambda --members 8 --steps 4 --region conus
```

Run the newest live forecast, hourly out to 96 hours. Our `bbdop-live.timer` starts this command every five minutes. It does nothing if the forecast already exists:

```bash
uv run bbdop-live
```

Run the upstream CLI directly against the isolated instance directories:

```bash
BBPOP_WEIGHTS=$PWD/instance/weights BBPOP_OBS=$PWD/instance/obs/demo \
	uv run python -m bbpop.forecast --model bb-dop --init 2026-08-07T00 --steps 2 --out ./instance/forecasts/custom
```

## Development Checks

Run unit tests, formatter checks, linter checks, and static type checks:

```bash
uv run pytest tests ../tests
uv run ruff format --check src tests
uv run ruff check src tests
uv run pyrefly check
```

## License

The code uses the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0), as Brightband's code does.
The probe weights use [CC BY-NC-SA 4.0](assets/probes/LICENSE.md), as Brightband's model weights do. They are not for commercial use.
Brightband did not review or approve this project.


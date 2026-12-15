# Path Prediction

Short-term aircraft trajectory prediction (1-20 min ahead) over Catalonia, the
Balearic Islands and the Valencian Community, combining a simple physics
model with machine learning that learns how that physics usually goes wrong.

Status: early stage, actively developed.

## How it works

```text
adsb.lol daily archive
  -> points inside the study zone        (scripts/build_day.py)
  -> cleaned tracks on a 10 s grid       (scripts/build_tracks.py)
  -> prediction cases every 60 s         (horizons 1, 2, 5, 10, 15, 20 min)
  -> physics prediction                  (straight, constant speed/track;
                                          vertical rate decaying over time)
  -> physics error, split into along-track, cross-track and vertical
  -> ML predicts that error              (HistGradientBoostingRegressor,
                                          one model per horizon and component)
  -> final prediction = physics + ML correction
```

The machine learning does not predict positions from scratch. It learns the
systematic residual of the physics baseline from the aircraft state (altitude,
ground speed, vertical rate, track), how that state changed over the last
2 minutes (turn rate, acceleration, altitude change) and, optionally, the
position itself, which acts as a memory of routes and approaches. Training
uses absolute-error loss, so rare extreme manoeuvres do not drag the model.

With a single day of data (2025-07-15, split by aircraft), median horizontal
error at 10 min goes from 5.2 NM with physics alone to 3.0 NM with the ML
correction including position. At 20 min, from 19.9 NM to 9.5 NM.

## Data

ADS-B traces come from the open adsb.lol daily archives
(`adsblol/globe_history_2025` releases on GitHub, ODbL 1.0). The planned
dataset is 10 consecutive summer days, 2025-07-13 to 2025-07-22, split into
train (13-19), validation (20-21) and test (22), plus two seasonal robustness
days (2025-01-15 and 2025-10-15) kept in `data/external/`.

`scripts/download_days.py` downloads those days (about 41 GB of archives),
verifies the asset sizes, builds `data/day_<day>.tar` and runs the two build
scripts per day. It resumes and skips finished days. Raw data, generated
parquet files and HTML output are git-ignored; only code lives in the repo.

## Running it

```powershell
$env:PYTHONPATH = "src"
python scripts\build_features.py 2025_07_15   # cache physics errors + features
python scripts\evaluate_baseline.py           # physics-only errors
python scripts\build_explorer.py              # interactive map -> output/explorer.html
python scripts\show_flight.py                 # one flight, minute by minute
```

`train_residuals.py`, `compare_baselines.py` and `diagnose.py` need the full
multi-day dataset in `data/` and say so if it is not there yet.

Origin/destination ablation, one extra line against the base learning:

```powershell
python scripts\build_callsigns.py             # callsigns from the daily archives
python scripts\fetch_routes.py --limit 9000   # origin/destination per callsign (adsbdb)
python scripts\compare_origin_destination.py  # base vs base + origin/destination
python scripts\build_explorer.py              # map with the purple OD line
```

The callsign is the last one broadcast at or before the prediction moment and
the route is that callsign's scheduled origin/destination, so nothing looks
at the future of the track. The route database is today's, not a historical
flight-plan archive, which is noise the validation days show.

## Next inputs to add

In rough order of expected impact, each one kept only if it improves the
validation days (especially p90 error, not just the median):

1. Intent: origin, destination, flight plan / STAR / runway. The biggest
   errors at 10-20 min are turns, descents and slowdowns that only make sense
   knowing where the aircraft is going. Needs a data source beyond adsb.lol,
   and it must be information available at prediction time, never inferred
   from the future of the same track.
2. Wind (and temperature) at altitude, e.g. from ERA5, interpolated to each
   case. Current speed/track already include today's wind; the wind the
   aircraft will meet while climbing or descending is new information.
3. Aircraft type and operator, already present in the adsb.lol archives but
   not yet carried into the tracks.
4. ATC context: time of day, runway configuration, traffic density, sector.
   With position, time and destination, the model can learn typical
   vectoring patterns by itself.
5. Longer history: the shape of the last 5-10 minutes, not just the change
   over the last 2.

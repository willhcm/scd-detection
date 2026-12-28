# scd-detection

Finds subcircular depressions (SCDs) in digital elevation models (DEMs) and saves them as a shapefile. 

## Setup

```bash
git clone https://github.com/willhcm/scd-detection.git
cd scd-detection
conda env create -f environment.yml
conda activate scd_env
pip install -e .
```

You also need two trained models, which are not included in this repository:

- a **proposal model**, which finds possible SCDs
- a **decoupled veto model**, which removes likely false positives (optional).

## Run

```bash
python src/scd/scripts/predict.py \
    --dem_path dem.tif \
    --native_res 30 \
    --resolutions 10 20 30 \
    --model_state_path models/detector.pt \
    --veto_model_state_path models/veto.pt \
    --run_name my_run
```

Set `--native_res` to the resolution of your DEM in metres. `--resolutions` are the resolutions to search at: finer ones find smaller SCDs, coarser ones find larger SCDs.

Other useful options:

- `--no_veto`: run without a veto model
- `--device cpu`: run without a GPU
- `--return_unvetoed`: also save the probability map from before the veto
- `--help`: list every option

`--dem_path` can also be a folder of `.tif` tiles. They are joined into `merged.tif` in the same folder, so use that file next time.

## Results

Each run creates `results/<run_name>/`. The main output is `predictions.shp`, with one polygon per SCD:

| Column | Meaning |
|---|---|
| `score` | Detection score, from 0 to 1 |
| `area_m2` | Area in square metres |
| `depth_m` | Depth relative to the surroundings in metres (negative is lower) |
| `dw_ratio` | Depth divided by half the width |
| `circ` | Circularity, where 1 is a circle |

The last three need the veto model. The folder also contains `covered_bounds.txt`, which records the DEM's extent and coordinate system.

## Tests

```bash
pip install -e ".[test]"
pytest
```

## Licence

[MIT](LICENSE)

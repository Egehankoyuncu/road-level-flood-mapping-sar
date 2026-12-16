# Road-level flood mapping from SAR (ATLAS)

Work in progress. This repository evaluates Sentinel-1 SAR flood maps **at the road-segment level**, not only per pixel.
Flood maps are trained and tested on the hand-labelled part of Sen1Floods11 (446 chips, 11 flood events), and each
chip is overlaid with Overture Maps road segments (release 2026-11-18). The question is how much pixel-level
accuracy overstates what a flood map tells us about which roads are flooded, especially on flood events the model
has never seen.

## What is evaluated

- **Models:** Otsu threshold (S1, as shipped with Sen1Floods11), LightGBM on S1 features, LightGBM on S1+S2
  features (optimistic upper bound, since the labels were drawn using S2), and a small CPU U-Net on S1 VV/VH
  (about 0.48M parameters).
- **Splits:** the official Sen1Floods11 split; leave-one-event-out (LightGBM); four event-group holdout (U-Net):
  g1 USA+Sri-Lanka, g2 India+Mekong+Bolivia, g3 Paraguay+Pakistan+Nigeria, g4 Ghana+Spain+Somalia.
- **Scores:** pixel IoU / recall / precision on all labelled pixels and on road pixels only; segment-level
  recall, precision and F1, where a segment counts as flooded when at least 20% of its labelled pixels in a chip
  are water (segments with at least 5 labelled pixels).

## Results so far (all chips, held-out events)

| Model | Split | Pixel IoU | Road-pixel IoU | Segment recall | Segment F1 |
|---|---|---|---|---|---|
| Otsu S1 | none | 0.49 | 0.18 | 0.34 | 0.30 |
| LightGBM S1 | leave-one-event-out | 0.52 | 0.25 | 0.36 | 0.41 |
| U-Net S1 | 4 event groups | 0.60 | 0.32 | 0.62 | 0.49 |
| LightGBM S1+S2 | leave-one-event-out | 0.84 | 0.70 | 0.88 | 0.85 |

Full numbers, including the official test split, are in `results/summary.csv` and `results/summary_exp2.csv`.
1,816 road segments are flooded under the rule above; about two thirds of them are in the Spain event.

## Repository layout

- `code/`
  - `s1f_bounds.py`: reads chip bounds and label counts from the public Sen1Floods11 bucket → `chips.json`
  - `ov_roads.py`, `ov_roads_all.py`: pulls Overture transportation segments for each event's area (anonymous S3)
  - `road_stats.py`: road coverage per chip → `roadstats_all.json`
  - `roadmasks.py`: rasterises road segments onto each chip's 10 m grid (segment id per pixel)
  - `atlas_feats.py`: S1/S2 features; `atlas_exp1.py`: Otsu and LightGBM runs; `atlas_summary.py`: aggregates
  - `atlas_unet.py`: U-Net training/prediction (`official`, `group4`, or leave-one-event-out); `atlas_exp2_score.py`: scoring
- `data/`
  - `roadmasks_overture_2026-11-18.tgz`: one `roadmask/<chip>.npz` (array `seg`, 512×512 int32 segment ids) per
    chip, plus `meta.json` with each segment's Overture id and road class. Derived from Overture only.
  - `chips.json`: chip bounds and flood/valid pixel counts; `roadstats_all.json`: road coverage per chip
- `results/`: per-chip confusion counts (`chip_scores*.csv`), per-event scores (`by_event*.csv`), summaries and run logs

## How to reproduce

1. `pip install -r requirements.txt`
2. Download Sen1Floods11 v1.1 hand-labelled data (S1Hand, S2Hand, LabelHand, S1OtsuLabelHand and
   `splits/flood_handlabeled`) from the public bucket `gs://sen1floods11/v1.1` into a working folder.
   The scripts currently expect `/home/user/work/s1f` (`data/` for rasters, `roadmask/` for road masks);
   edit the `D` path at the top of each script if needed.
3. Either extract `data/roadmasks_overture_2026-11-18.tgz` into that folder, or rebuild the masks with
   `ov_roads.py` / `ov_roads_all.py` and then `roadmasks.py`.
4. Run `atlas_exp1.py` then `atlas_summary.py` (Otsu, LightGBM). Run `atlas_unet.py group4 <steps>` and
   `atlas_unet.py official <steps>`, then `atlas_exp2_score.py` (U-Net). Training progress for the reported run is in
   `results/atlas_exp2.log`.

## Data availability

- **Sen1Floods11** (Bonafilia et al., 2020, CVPR Workshops) is used for imagery and flood labels. No open licence
  could be confirmed for it (its STAC catalog lists the licence as "proprietary"), so **no Sen1Floods11 imagery or
  labels are redistributed here**. Download them from the original source as described above.
- **Overture Maps** transportation data (release 2026-11-18) is used for roads; it is derived from OpenStreetMap
  and distributed under ODbL. The road masks in `data/` are derived from it and carry the same attribution
  requirement: © OpenStreetMap contributors, Overture Maps Foundation.
- All results in `results/` were produced by the code in this repository.

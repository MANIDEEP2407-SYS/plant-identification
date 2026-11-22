# Attribution and licensing

This project uses only openly-licensed data and openly-licensed pretrained
model weights. All licenses permit the research use documented here.

## Imagery

- **Overhead (aerial):** USDA National Agriculture Imagery Program (NAIP).
  US public domain. Served through Microsoft Planetary Computer's STAC
  endpoint (planetarycomputer.microsoft.com/api/stac/v1, collection
  `naip`). No account or signing agreement is required for anonymous use;
  rasterio is called against pre-signed asset hrefs.
- **Street-level:** Mapillary (graph.mapillary.com). Imagery is licensed
  under Creative Commons Attribution-ShareAlike 4.0 International
  (CC BY-SA 4.0). © Mapillary contributors.

## Inventories (tree species ground truth)

- **New York City 2015 Street Tree Census** (dataset `uvpi-gqnh` on
  data.cityofnewyork.us). Published under CC0 by the New York City
  Department of Parks and Recreation. Species identifications were made
  by trained volunteers during a 2015 field census.
- **San Francisco Street Tree List** (dataset `tkzw-k3nq` on
  data.sfgov.org). Published under CC0 by the San Francisco Department of
  Public Works. Species identifications are from municipal maintenance
  records.

## Model weights

- **ResNet-50 ImageNet-1k V2 weights** from torchvision, originally
  trained by the PyTorch Foundation; weights are released under the
  torchvision Apache-2.0 license.

## Software

- Python packages (numpy, pandas, scikit-learn, PyTorch, torchvision,
  rasterio, pyproj, planetary-computer, pystac-client, Pillow, Mapillary
  Python SDK equivalents): all BSD / MIT / Apache-2.0 compatible.

## Caveats

- NAIP coverage over the two study areas is primarily from 2020–2022
  acquisitions; images are therefore up to several years older than the
  2015 NYC inventory. The resulting phenological and canopy-change
  mismatch is treated as a dominant error source in the analysis.
- Mapillary coverage is sparse in parts of midtown Manhattan and in
  gated or restricted-access blocks. Trees without a matching
  street-level image are excluded from the fusion evaluation.
- The 2015 NYC inventory is a snapshot in time; some trees have been
  removed, replaced, or died since. Our evaluation treats inventory
  species labels as ground truth with the knowledge that an unknown
  fraction will be inaccurate.

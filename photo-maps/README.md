# Sights in Sight

Abusing Vector Search for naming every tourist attraction you can see.
A map lists what is around you, but not what hides behind the next street, so this demo also checks the hills, houses and trees in between.

Standing on Calton Hill in Edinburgh, you see about a quarter of the attractions mapped on this side of the city.
These are some of them, and notice how the view jumps from the hill itself to towers and rooftops across the valley:

```text
- National Monument of Scotland, 59 m away
- Nelson Monument, 63 m away
- Political Martyrs' Monument, 247 m away
- Scott Monument, 707 m away
- St Giles' Cathedral, 777 m away
- Edinburgh Castle, 1275 m away
- One O'Clock Gun, 1292 m away
```

## How It Works

Every attraction is a tiny vector: its latitude, longitude and altitude.
The distance between two of them is a straight line in meters, and a match also needs a clear line of sight.

- __Rasterio__ turns two laser scans of the city into height grids with 1-meter cells: one of the bare ground, and one that includes buildings and trees.
- __USearch__ links attractions to their neighbors in a graph, so a search walks towards you instead of measuring every distance.
  It then follows each sight line across the grid, bending it for the Earth's curve and the air's refraction, and drops the attractions that something blocks.
- __NumKong__ ranks attractions by distance alone, as a plain nearest-neighbor search would.
  It follows Vincenty's formula for a slightly flattened Earth, where a perfect sphere would be meters off within a city.
- __PyProj and NumPy__ repeat the job without the index, checking every sight line twice per meter, to score the answers.

The grid is handed to the index once, and the question stays short:

```python
index = GeospatialIndex.init_ram(terrain={"heights": heights, ...})
index.insert(keys, attractions)
index.search(here, 100, metres=3_000, relation=GeospatialRelation.VISIBLE)
```

The observer's eyes are 1.7 m above the bare ground, and each attraction sits half a meter above the highest cell of its mapped outline.
Without that half meter, a roof can hide behind itself.

## Results

I picked random streets, squares and parks, and compared four answers with an exact scan of every sight line.
A pair is one place and one attraction near it:

| Answer                        |  Pairs | Precision | Recall |
| :---------------------------- | -----: | --------: | -----: |
| 10 nearest by Vincenty        |  4,000 |      3.2% |  22.8% |
| All attractions nearby        | 27,148 |      2.1% | 100.0% |
| Not hidden by hills           |  8,679 |      6.6% | 100.0% |
| Not hidden by hills or houses |    563 |     99.8% |  98.8% |

> 400 places, 124 attractions and 569 pairs in view within 3 km.
> Precision is the share of named pairs that are in view, and recall is the share of pairs in view that got named.

Being close says little about being visible, as almost all of the nearest attractions are out of sight.
Hills hide most of them, and buildings and trees nearly all of the rest.
From most places you see none at all, so open spots like Calton Hill dominate the score.

A few things don't work:

- A grid keeps one height per cell, so you can't look under bridges or through arches, and trees are as solid as houses.
- An attraction counts as visible if its highest point is, so you may miss the roof while standing at the door.
- A place inside a building, like a gallery, counts as its building.
- With so few attractions, the graph doesn't help, and measuring every distance takes about as long.

## Running It

You need [uv](https://docs.astral.sh/uv/), CMake 4.3 and a C++23 compiler, as both libraries build from source in about a minute.
Download the two scans, 860 MB together, and the attractions:

```sh
lidar=https://srsp-open-data.s3.eu-west-2.amazonaws.com/lidar/phase-5
curl -o surface.tif $lidar/dsm/27700/gridded/NT27SE_50CM_DSM_PHASE5.tif
curl -o ground.tif $lidar/dtm/27700/gridded/NT27SE_50CM_DTM_PHASE5.tif
curl -A photo-maps --fail --retry 9 --retry-all-errors -o attractions.json https://overpass-api.de/api/interpreter --data-urlencode 'data=
  [out:json][bbox:55.916,-3.202,55.959,-3.122];
  (nwr[tourism~"attraction|viewpoint|museum|gallery"][name];
  nwr[historic~"castle|monument|city_gate|ruins|tower"][name]; nwr[man_made=tower][name];);
  out tags bb;'
```

Then ask for the view from a latitude and a longitude, all around or only where a camera points:

```sh
uv run attractions.py 55.9548 -3.1828
uv run attractions.py 55.9548 -3.1828 --heading 240
```

Add `--threads 4` to leave some cores alone, or `--traversal scan` to check attractions one by one instead of walking the graph.
Both name the same attractions.

NVIDIA and AMD GPUs are picked by name, like `--devices cuda:0,cuda:1` or `--devices rocm:0`, and can only walk for now.
They need USearch built with `USEARCH_CUDA_ARCH` or `USEARCH_ROCM_ARCH`, and weren't tested yet.
Apple GPUs have no 64-bit floats, so they can't check sight lines.

### Data Credits

- Heights come from the [Scottish Public Sector LiDAR](https://remotesensingdata.gov.scot/).
  Contains public sector information licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
- Attractions are © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), under the Open Database License.

Read [the article](https://ashvardanian.com/posts/abusing-vector-search/) for the idea behind these demos, and see [USearch](https://www.unum.cloud/engines/usearch) for the engine.

# Molecular Lookalikes

Can you recognize a molecule after it bends?
Parts of a molecule can rotate around a bond, giving the same molecule several shapes, called _conformers_.
Give [USearch](https://www.unum.cloud/engines/usearch) one shape and see if it can pick out the same molecule in a different pose.

You can also look for the closest _other_ molecule.
In this example the winner by bonds shares more of the fingerprint, but the winner by shape has a closer arrangement of atoms.

| Starting row | Nearest by | Other row | Tanimoto, higher is closer | Shape gap, lower is closer |
| -----------: | :--------- | --------: | -------------------------: | -------------------------: |
|            0 | Bonds      |    40,420 |                      42.3% |                      8.784 |
|            0 | Shape      |    46,602 |                      16.3% |                      4.344 |

## Running It

You need [uv](https://docs.astral.sh/uv/), CMake and a C++23 compiler to build the pinned prereleases.
Run the demo, then pass either row from the answer back to it to explore that neighbor.

```sh
uv run molecules.py
uv run molecules.py --row 40420
uv run molecules.py --row 46602 --traversal walk
```

The default `--traversal scan` scores every molecule on the CPU.
A `walk` follows links between neighbors and can miss a closer match.
GPUs are picked by name, like `--devices metal:0` or `--devices cuda:0,cuda:1`, if USearch is built with their kernels.
On a Mac, those come from Metal, which can only walk for now.

```sh
uv run --config-settings-package usearch:cmake.define.USEARCH_METAL_ARCH=all molecules.py --traversal walk --devices metal
```

PyArrow reads just the columns it needs from the first row group of the [USearchMolecules example](https://github.com/unum-science/USearchMolecules#dataset-structure) on each run.
The [AWS registry](https://registry.opendata.aws/usearch-molecules/) lists Apache 2.0 for the keys, indexes and code.
The compounds retain the terms of their sources, [PubChem](https://pubchem.ncbi.nlm.nih.gov/), [GDB-13](https://zenodo.org/records/5172018) and [Enamine REAL](https://enamine.net/compound-collections/real-compounds/real-database).

## How It Works

[USearchMolecules](https://doi.org/10.5281/zenodo.21613663) gives each molecule a permanent key.
[StringZilla](https://github.com/ashvardanian/StringZilla) checks that both tables list the same keys in the same order, so a row number works in either view.
The program prints the atoms and bonds of the chosen molecule and its matches in a shorthand called SMILES.

- __Bonds.__
  An ECFP4 fingerprint switches on bits for the neighborhoods around atoms, reaching out as far as two bonds.
  The Tanimoto similarity is the fraction of bits set in both fingerprints among those set in either.
  USearch minimizes the Jaccard distance, one minus that fraction.
- __Shape alone.__
  Imagine measuring the distance to every atom from the center of the molecule, then repeating from other landmarks near the center and at the extremes.
  [USR](https://doi.org/10.1186/1758-2946-4-27) summarizes each group of distances by its average, spread and skew.
  Rotating the molecule leaves those distances unchanged.
- __Shape and types.__
  USRCAT repeats the measurements for groups of atoms, including those that can donate or accept a hydrogen bond.
  The shape gap is the Euclidean distance between these summaries.
  It has no direct interpretation in angstroms.
  The [published USRCAT score](https://doi.org/10.1186/1758-2946-4-27) uses absolute differences instead.

The trick is to index only the lowest-energy conformer in each row.
The query is the second conformer, sampled only from molecules whose full USRCAT vector changed.
Asking the fingerprint to do this would give away the answer, since bending leaves the fingerprint unchanged.

## What Changes

| Search                      | Values per shape | Same molecule first | In the top ten |
| :-------------------------- | ---------------: | ------------------: | -------------: |
| Random order, expected      |                … |              0.002% |         0.015% |
| Shape alone, exact scan     |               12 |              32.62% |         43.07% |
| Shape and types, exact scan |               60 |              72.75% |         82.13% |
| Shape and types, CPU walk   |               60 |              72.66% |         82.03% |
| Shape and types, Metal walk |               60 |              72.66% |         82.03% |

> 1,024 distinct queries drawn with seed 0 from 65,536 molecules, with 16-bit floats for shapes and 2,048 bits per fingerprint.
> The extra row picked for display uses its first conformer and never counts toward the scores.

Atom types help distinguish molecules that share an outline.
Even with an exact scan, a different molecule can resemble the query more closely than its own first conformer.

Now take the query molecule out of both lists and ask how many other neighbors they share.
Requesting an extra neighbor keeps both lists the same length even if only one of them contained the query.

| Lists compared                       | Overlap among ten nearest |
| :----------------------------------- | ------------------------: |
| Independent random lists, expected   |                    0.015% |
| Bonds and shape with types, CPU scan |                    1.836% |

The lists agree more often than chance, yet following the bonds usually takes you somewhere different from following the shape.
This is a screen for structural similarity.
The sample has no binding measurements, so the demo cannot tell you whether two molecules have the same biological activity.

## Search Costs

| Representation  | Engine     |  Build |     Scan | Scan recall |     Walk | Walk recall |
| :-------------- | :--------- | -----: | -------: | ----------: | -------: | ----------: |
| Shape and types | USearch v2 | 0.97 s | 227.6 ms |     100.00% |  31.8 ms |      99.92% |
| Shape and types | USearch v3 | 1.33 s |  19.3 ms |      99.99% |  38.0 ms |      99.93% |
| Bonds           | USearch v2 | 2.30 s | 352.0 ms |     100.00% |  87.9 ms |      99.81% |
| Bonds           | USearch v3 | 2.98 s |  44.5 ms |     100.00% | 137.2 ms |      99.80% |

> Apple M5 Pro, 6 CPU threads, 1,024 queries per batch, connectivity 32, insertion expansion 128 and search expansion 256.
> Medians of 3 alternating runs of USearch v2.26.6 and v3.0.0rc1 on a busy machine, timing warm searches separately from each build.

[NumKong](https://github.com/ashvardanian/NumKong) scored every pair independently with its packed kernels.
Recall@10 credits returned neighbors at least as close as the tenth exact one, including ties and excluding the query itself for fingerprints.
The exhaustive shape search and the independent scan disagreed on one neighbor at the floating-point cutoff.
Graph builds can also vary between runs.

At this size the new scan beats both graph walks on both representations.
The older engine built the graphs faster and its walks were faster, especially for fingerprints.
A scan and a walk read the same index, so the demo always builds the graphs, which takes about as long as the download.

Read [Abusing Vector Search](https://ashvardanian.com/posts/abusing-vector-search/) for the other demos.

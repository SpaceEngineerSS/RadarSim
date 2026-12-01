# Citing RadarSim

If RadarSim was part of work you publish, please cite the version you used.
The repository's `CITATION.cff` holds the data, and GitHub's *Cite this
repository* button turns it into APA or BibTeX.

```bibtex
@software{radarsim,
  author  = {Gümüş, Mehmet},
  title   = {{RadarSim}: a look-by-look radar simulator},
  version = {5.0.0},
  year    = {2026},
  url     = {https://github.com/SpaceEngineerSS/RadarSim}
}
```

For results to be repeatable, give with the citation:

- the version (`radarsim --version`),
- the scenario file, or the name of the built-in scenario,
- the seed.

A recording (`--record run.h5`) holds all three together with the run itself.

The models are not mine. A result that rests on one of them should cite its
source as well: the [references](references.md) list them, and each
[model page](models/detection.md) says which is used where.

## Licence

RadarSim is released under the MIT licence: use it, change it and pass it on,
with the licence text kept. It comes without warranty. It is a tool for study
and teaching, and its results are not a basis for decisions about real
equipment.

# External evaluation protocol

The existing binary and three-class results use within-source held-out splits. Those results are not proof of real-world generalization.

1. Freeze the model and decision threshold **before** collecting or viewing performance on the external corpus.
2. Independently source licensed photos of birds and forests from a collection not used in training. Obtain unrelated scenes (other animals, buildings, streets) for the separate out-of-distribution challenge. Record the original source URL and license per image; manually check permission, labels and near-duplicates.
3. Organize the external corpus into `bird/`, `forest/` and optionally `other/`; record a CSV manifest with `path,label,source_url,license,sha256`. Include the relative path (e.g. `bird/image.jpg`) and the lowercase SHA-256 of each approved file.
4. Run the exact-hash and manifest preflight against the original full training/validation/test collection, not just a sample:

```sh
python src/validate_external.py --root /path/to/external --manifest /path/to/manifest.csv --training-root data/split
```

The preflight checks exact duplicate bytes, membership and metadata completeness, not perceptual duplicate images or license validity. Do not upload images you do not have permission to redistribute.

5. For the binary learner, copy the checked bird and forest subdirectories into a separate in-domain directory, and keep the checked `other/` folder separate:

```sh
python src/evaluate.py --model models/model.pkl --test /path/to/in-domain --ood /path/to/external/other --threshold 0.8
```

Omit the OOD argument if no approved challenge images are available. Record accuracy with counts and Wilson interval, class precision/recall/F1, confusion matrix and OOD high-confidence rate. Do not tune on the external test or report it as independent if overlap or source provenance is uncertain.

**Status:** the preflight and its rejection tests exist, but a new licensed independent image corpus and model evaluation are still required. No new accuracy score is claimed.

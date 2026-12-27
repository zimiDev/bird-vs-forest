"""Dataset preprocessing regression tests with local synthetic fixtures only."""

from pathlib import Path

from PIL import Image

from src.clean_split import clean, is_image_ok, split


def test_clean_rejects_corrupt_and_small_images_and_deduplicates_across_classes(tmp_path):
    raw = tmp_path / "raw"
    bird = raw / "bird"
    forest = raw / "forest"
    bird.mkdir(parents=True)
    forest.mkdir()
    image = Image.new("RGB", (96, 96), "red")
    # Identical image under both class labels must be removed before splitting.
    image.save(bird / "a.png")
    image.save(forest / "duplicate.png")
    Image.new("RGB", (32, 32), "blue").save(bird / "small.png")
    (forest / "corrupt.png").write_text("not an image", encoding="utf-8")

    assert is_image_ok(bird / "a.png")
    assert not is_image_ok(bird / "small.png")
    assert not is_image_ok(forest / "corrupt.png")

    dst = tmp_path / "clean"
    clean(raw, dst, 0)
    images = list(dst.rglob("*.jpg"))
    assert len(images) == 1
    assert images[0].parent.name == "bird"
    assert is_image_ok(images[0])


def test_split_is_stratified_disjoint_and_reproducible(tmp_path):
    clean_dir = tmp_path / "clean"
    for label in ("bird", "forest"):
        folder = clean_dir / label
        folder.mkdir(parents=True)
        for idx in range(20):
            # Only split copies these files; contents need not represent real data.
            Image.new("RGB", (64, 64), (idx, 0, 0)).save(folder / f"{idx:02}.png")

    def partition(dst: Path):
        split(clean_dir, dst)
        groups = {}
        for kind, n in (("train", 14), ("valid", 3), ("test", 3)):
            group = set()
            for label in ("bird", "forest"):
                paths = list((dst / kind / label).glob("*.png"))
                assert len(paths) == n
                group.update((label, path.name) for path in paths)
            groups[kind] = group
        return groups

    first = partition(tmp_path / "first")
    second = partition(tmp_path / "second")
    assert first == second
    assert not first["train"] & first["valid"]
    assert not first["train"] & first["test"]
    assert not first["valid"] & first["test"]
    assert len(set.union(*first.values())) == 40

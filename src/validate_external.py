"""Preflight a separately collected evaluation corpus with provenance and exact hashes.

Does not download images, train a model, certify legal rights or claim independent accuracy.
"""
import argparse
import csv
import hashlib
from pathlib import Path

EXTENSIONS={".jpg",".jpeg",".png",".webp"}

def sha256(path):
    digest=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()

def validate(root,manifest,training_root):
    root,training_root=root.resolve(),training_root.resolve()
    if not root.is_dir() or not training_root.is_dir():
        raise ValueError("Evaluation and training directories must exist")
    if root==training_root or root in training_root.parents or training_root in root.parents:
        raise ValueError("Use separate evaluation and training directories")
    def images(base):
        return {p.relative_to(base).as_posix():p for p in base.rglob("*")
                if p.is_file() and p.suffix.lower() in EXTENSIONS}
    training_images=images(training_root)
    if not training_images:
        raise ValueError("Training corpus is empty; cannot check for overlap")
    training_hashes={sha256(p) for p in training_images.values()}
    actual=images(root)
    if not actual:
        raise ValueError("Evaluation corpus is empty")
    with manifest.open(encoding="utf-8",newline="") as f:
        reader=csv.DictReader(f)
        required={"path","label","source_url","license","sha256"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Manifest missing required columns")
        rows=list(reader)
    seen_paths=set();seen_hashes=set();labels={}
    for row in rows:
        path=row["path"]
        if path in seen_paths or path not in actual:
            raise ValueError("Unknown or repeated manifest path")
        p=actual[path]
        if p.is_symlink() or not p.resolve().is_relative_to(root):
            raise ValueError("Evaluation image escapes corpus")
        label=row["label"]
        if label not in {"bird","forest","other"} or p.parent.name != label:
            raise ValueError("Invalid label or folder mismatch")
        if not row["source_url"].startswith("https://") or not row["license"].strip():
            raise ValueError("Every image requires HTTPS source and stated license")
        digest=sha256(p)
        if digest!=row["sha256"].lower() or digest in training_hashes or digest in seen_hashes:
            raise ValueError("Hash mismatch or exact duplicate/overlap")
        seen_paths.add(path);seen_hashes.add(digest)
        labels[label]=labels.get(label,0)+1
    if seen_paths!=set(actual):
        raise ValueError("Every image must appear in the manifest")
    if not {"bird","forest"}.issubset(labels):
        raise ValueError("Both in-domain classes are required")
    return labels

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--training-root",type=Path,required=True)
    args=p.parse_args()
    print("Exact-hash and provenance preflight passed:",validate(args.root,args.manifest,args.training_root))
    print("Manual source, license, class-label and perceptual-duplicate review still required.")

if __name__=="__main__":main()

import csv
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from validate_external import validate

def fixture(tmp_path):
    root=tmp_path/"external"; train=tmp_path/"training"
    train.mkdir();(train/"known.png").write_bytes(b"training")
    manifest=tmp_path/"manifest.csv"
    rows=[]
    for label in ("bird","forest","other"):
        p=root/label/"example.png";p.parent.mkdir(parents=True)
        data=label.encode();p.write_bytes(data)
        rows.append({"path":f"{label}/example.png","label":label,"source_url":"https://example.test/image","license":"fixture only","sha256":hashlib.sha256(data).hexdigest()})
    return root,train,manifest,rows

def write(manifest,rows):
    with manifest.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

class ExternalManifestTests(unittest.TestCase):
    def test_valid(self):
        with tempfile.TemporaryDirectory() as t:
            root,train,manifest,rows=fixture(Path(t));write(manifest,rows)
            self.assertEqual(validate(root,manifest,train),{"bird":1,"forest":1,"other":1})

    def test_reject(self):
        for failure in ("overlap","missing","hash","duplicate_path","label","source"):
            with self.subTest(failure=failure),tempfile.TemporaryDirectory() as t:
                root,train,manifest,rows=fixture(Path(t))
                if failure=="overlap":(train/"known.png").write_bytes(b"bird")
                if failure=="missing":rows.pop()
                if failure=="hash":rows[0]["sha256"]="0"*64
                if failure=="duplicate_path":rows.append(rows[0])
                if failure=="label":rows[0]["label"]="forest"
                if failure=="source":rows[0]["source_url"]=""
                write(manifest,rows)
                with self.assertRaises(ValueError):validate(root,manifest,train)

if __name__=="__main__":unittest.main()

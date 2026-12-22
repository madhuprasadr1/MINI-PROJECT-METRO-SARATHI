import argparse
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from metro_sarathi.prepare import import_yolo, prepare_crowd, prepare_metro


class PrepareTests(unittest.TestCase):
    def test_crowd_three_types(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            images = root/"images"
            images.mkdir()
            for name in ("a", "b"):
                Image.new("RGB", (100, 80)).save(images/(name+".jpg"))
                row = {"ID": name, "gtboxes": [{"tag": "person", "fbox": [5, 5, 40, 60],
                    "vbox": [8, 8, 30, 45], "hbox": [10, 8, 12, 12]}]}
                (root/(name+".odgt")).write_text(json.dumps(row)+"\n", encoding="utf-8")
            a = argparse.Namespace(images=images, output=root/"out", train_odgt=root/"a.odgt",
                val_odgt=root/"b.odgt", test_odgt=None, drop_ignored_images=True)
            prepare_crowd(a)
            for kind in ("full", "visible", "head"):
                self.assertTrue((root/"out"/kind/"data.yaml").is_file())
                self.assertTrue((root/"out"/kind/"labels/train/a.txt").is_file())
            heads = json.loads((root/"out/heads_train.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(heads["points"], [[16, 14]])

    def test_metro_group_split_and_missing(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            images, xml = root/"images", root/"xml"
            images.mkdir()
            xml.mkdir()
            for name in ("a_1", "b_1", "c_1", "missing_1"):
                if name != "missing_1":
                    Image.new("RGB", (100, 80)).save(images/(name+".jpg"))
                text = (f"<annotation><filename>{name}.jpg</filename><size><width>100</width>"
                        "<height>80</height></size><object><name>person</name><bndbox>"
                        "<xmin>5</xmin><ymin>5</ymin><xmax>40</xmax><ymax>60</ymax>"
                        "</bndbox></object></annotation>")
                (xml/(name+".xml")).write_text(text, encoding="utf-8")
            prepare_metro(argparse.Namespace(images=images, annotations=xml, output=root/"out",
                                             seed=42, strict=False))
            self.assertTrue((root/"out/data.yaml").is_file())
            self.assertEqual(len((root/"out/counts.csv").read_text(encoding="utf-8").splitlines()), 4)

    def test_crowd_missing_odgt_fails_fast(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            a = argparse.Namespace(images=root/"nonexistent_images", output=root/"out",
                train_odgt=root/"missing_train.odgt", val_odgt=root/"missing_val.odgt",
                test_odgt=None, drop_ignored_images=True)
            with self.assertRaisesRegex(FileNotFoundError, "ODGT annotation file not found"):
                prepare_crowd(a)
            self.assertFalse((root/"out").exists())

    def test_metro_stratified_split(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            images, xml = root/"images", root/"xml"
            xml.mkdir()
            for cat in ("Platform", "Stairs"):
                (images/cat).mkdir(parents=True)
                for g in range(1, 4):
                    name = f"{cat.lower()}{g:02d}_1"
                    Image.new("RGB", (100, 80)).save(images/cat/(name+".jpg"))
                    text = (f"<annotation><filename>{name}.jpg</filename><size><width>100</width>"
                            "<height>80</height></size><object><name>person</name><bndbox>"
                            "<xmin>5</xmin><ymin>5</ymin><xmax>40</xmax><ymax>60</ymax>"
                            "</bndbox></object></annotation>")
                    (xml/(name+".xml")).write_text(text, encoding="utf-8")
            prepare_metro(argparse.Namespace(images=images, annotations=xml, output=root/"out",
                                             seed=42, strict=False, no_stratify=False))
            import csv
            with (root/"out/counts.csv").open(newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            for sp in ("train", "val", "test"):
                cats = {r["category"] for r in rows if r["split"] == sp}
                self.assertEqual(cats, {"Platform", "Stairs"})

    def test_import_yolo_drop_empty(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src = root/"src"
            for sp in ("train", "val"):
                (src/sp/"images").mkdir(parents=True)
                (src/sp/"labels").mkdir(parents=True)
                Image.new("RGB", (64, 64)).save(src/sp/"images/keep.jpg")
                (src/sp/"labels/keep.txt").write_text("0 0.5 0.5 0.2 0.4\n", encoding="utf-8")
                Image.new("RGB", (64, 64)).save(src/sp/"images/empty.jpg")
                (src/sp/"labels/empty.txt").write_text("2 0.5 0.5 0.2 0.2\n", encoding="utf-8")
            import_yolo(argparse.Namespace(source=src, output=root/"out", class_id=0, drop_empty=True))
            for sp in ("train", "val"):
                self.assertTrue((root/"out/images"/sp/"keep.jpg").is_file())
                self.assertFalse((root/"out/images"/sp/"empty.jpg").exists())


if __name__ == "__main__":
    unittest.main()

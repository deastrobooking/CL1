import gzip
import json
from pathlib import Path
import tempfile
import unittest

import studio_catalog as catalog


class CatalogTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def index(self, name, lines):
        with gzip.open(self.root / (name + ".csv.gz"), "wt") as f:
            f.write(lines)

    def test_join_by_song_and_track(self):
        self.index("songs", "song_id,chunk,song_length,n_stems_on_disk,subset:multitrack,subset:bdgp\n"
                            "solo,2,5,1,False,False\nkit,3,30,4,True,True\n")
        rows = "song_id,chunk,track,is_drum\nkit,3,1,True\nkit,3,0,False\nkit,3,3,False\nkit,3,2,False\n"
        self.index("stems", rows)
        report = catalog.spdmx(self.root, 1, 64)
        self.assertEqual(report["summary"]["eligible"], 1)
        self.assertEqual(report["candidates"][0]["drums"], [1])
        self.assertEqual(report["candidates"][0]["rest"], [0, 2, 3])
        self.index("stems", rows.replace("3,2,False", "3,1,False"))
        with self.assertRaises(ValueError):
            catalog.spdmx(self.root, 1, 64)

    def test_mismatched_index_is_rejected(self):
        self.index("songs", "wrong")
        with self.assertRaises(ValueError):
            catalog.indexes(self.root, False)

    def test_nsynth_groups_by_instrument_and_filters_out_of_range(self):
        path = self.root / "examples.json"
        path.write_text(json.dumps({str(p): dict(pitch=p, velocity=75, instrument=11,
                        instrument_family_str="bass", instrument_source_str="electronic")
                        for p in [97, 35, 21, 24]}))
        groups = catalog.nsynth(path, 2, 32)["candidates"]
        self.assertEqual(len(groups), 1)
        self.assertEqual([n["pitch"] for n in groups[0]["notes"]], [24, 35])


if __name__ == "__main__":
    unittest.main()

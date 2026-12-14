"""Local contract tests. All sources, panels and checkpoints are generated inside temp dirs."""
from contextlib import closing
from datetime import datetime, timedelta
import gzip
import json
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import pyarrow.parquet as pq

from scripts.workflow import mj_runtime as rt
from scripts.workflow.mahjong_collect import collect
from scripts.clean.mahjong_history import main as history
from scripts.clean import mahjong_panel as first
from scripts.clean.test_mj_panel import write_league
from scripts.ratings import mahjong_periods as second
from scripts.analysis import mahjong_event as event
from scripts.decisions import mahjong_replay as third
from scripts.decisions.test_mj_replay import fixture


def source(path, year):
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(year)
    raw = gzip.decompress(fixture()).decode()
    with closing(sqlite3.connect(path)) as db:
        db.execute("""CREATE TABLE logs (id TEXT PRIMARY KEY,date TEXT,num_players INTEGER,
          is_tonpu INTEGER,is_processed INTEGER,was_error INTEGER,log BLOB) WITHOUT ROWID""")
        for day in range(365):
            date = datetime(year,1,1,10)+timedelta(days=day)
            xml = raw
            for key, name in zip("ABCD",rng.choice(12,4,replace=False)):
                xml = xml.replace(f'="{key}"', f'="p{name}"')
            rank = rng.permutation(4)
            scores = [330,270,230,170]
            delta = ",".join(f"250,{scores[k]-250}" for k in rank)
            points = ",".join(f"{scores[k]},{[43,7,-17,-33][k]}" for k in rank)
            xml = xml.replace("<RYUUKYOKU/>", f'<RYUUKYOKU sc="{delta}" owari="{points}"/>')
            db.execute("INSERT INTO logs VALUES (?,?,4,0,1,0,?)",
                       (date.strftime("%Y%m%d")+"gm",date.isoformat(),gzip.compress(xml.encode(),mtime=0)))
        db.execute("INSERT INTO logs VALUES ('bad','bad',4,0,1,1,NULL)")
        db.commit()


class Pipeline(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=rt.ROOT)
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.args = SimpleNamespace(run_dir=base/"runs",platform="tenhou", years=[2018,2019,2020,2021],
             raw_dir=base/"raw",manifest=base/"manifest.json",scratch=None,limit=None,
             seed=8,frequency="both",annual_min=4,quarter_min=2,splits=3,pl_splits=2,bootstrap=2,
             simulations=2,inner_splits=2,batch=2,reduction=.2,collect_only=False,baseline_min=8,
             ridge=1e-5,per_player=1,prefix_every=2,chunk=7,workers=1,max_loss=0)

    def inputs(self):
        a = self.args
        files = {}
        for year in a.years:
            if a.platform=="tenhou":
                path = a.raw_dir/f"mahjong_amateur/tenhou/source_databases/tenhou-original-xml/{year}.db"
                source(path,year)
            else:
                path = a.raw_dir/"mahjong_pro/mleague/database.duckdb"
                path.parent.mkdir(parents=True,exist_ok=True)
                write_league(path)
            files["data/raw/"+path.relative_to(a.raw_dir).as_posix()] = {
                "sha256":rt.file_sha256(path), "size_bytes":path.stat().st_size}
        rt.write_json(a.manifest,{"files":files})

    def test_pipeline(self):
        a = self.args
        self.inputs()
        first.main(a)
        panel, report = rt.panel(a.run_dir,"tenhou",2018)
        self.assertEqual((report["stats"]["scanned"], report["stats"]["kept"]), (366,365))
        self.assertEqual(pq.read_table(panel).num_rows,1460)
        first.main(a)
        a.memory="512MB"
        history(a)
        out=a.run_dir/"data/processed/mahjong_amateur/experience/2018_2021/history.parquet"
        h=pq.read_table(out)
        self.assertEqual(h.num_rows,1460*4)
        self.assertEqual(sum(r==0 for r in h["experience_games"].to_pylist()),12)
        event.main(a)
        event.main(a)
        stats = rt.check(a.run_dir/"data/interim/mahjong_amateur/incumbents/to_2021_min_8")["stats"]
        self.assertEqual(set(r["model"] for r in stats["logits"]), {"pair","player"})
        self.assertEqual(len(stats["retention"]),30)
        for r in stats["logits"]:
            self.assertEqual(r["status"],"ok")
            if r["period"]=="2021Q2":
                self.assertEqual(r["change_pp"],0)
        a.years = [2018]
        second.main(a)
        ck = a.run_dir/"data/interim/mahjong_amateur/strength/min_4/2018"
        original = rt.check(ck)
        self.assertEqual(len(original["stats"]["results"]),6)
        # Simulate termination between two batches without changing the random stream.
        (ck/"complete.json").unlink()
        old = json.loads((ck/"split.json").read_text())
        old["rows"] = old["rows"][:2]
        del old["sha256"]
        rt.write_json(ck/"split.json",dict(**old,sha256=rt.digest(old)))
        second.main(a)
        self.assertEqual(rt.check(ck),original)
        a.collect_only=True
        second.main(a)
        a.workers=2
        third.main(a)
        dest=a.run_dir/"incoming"
        collect(a.run_dir,dest)
        self.assertTrue(list(dest.glob("strength_*.csv")))
        self.assertFalse((dest/"cohort.csv").exists())
        folder=a.run_dir/"data/processed/mahjong_amateur/replay/2018"
        sampled=pq.read_table(folder/"sample/games.parquet").to_pylist()
        self.assertEqual(sum(r["selected_by"] for r in sampled),12)
        self.assertTrue(all(0<r["inclusion_probability"]<=1 for r in sampled))
        outputs = [r for f in folder.glob("part_*/decisions.parquet") for r in pq.read_table(f).to_pylist()]
        self.assertEqual({r["game_id"] for r in outputs},{r["game_id"] for r in sampled})
        ids = {x["game_id"]:x["players"] for x in sampled}
        self.assertTrue(all(r["player_id"]==ids[r["game_id"]][r["seat"]] for r in outputs))
        self.assertTrue(any(r["prefix_checked"] for r in outputs))
        third.main(a)
        a.per_player=2
        with self.assertRaisesRegex(ValueError,"Changed inputs"):
            third.main(a)
        with panel.open("ab") as file:
            file.write(b"changed")
        with self.assertRaisesRegex(ValueError,"integrity failure"):
            rt.panel(a.run_dir,"tenhou",2018)

    def test_league_and_invalid_hash(self):
        a = self.args
        a.platform, a.years = "mleague",[2020]
        self.inputs()
        a.run_dir.mkdir()
        original = a.manifest.read_bytes()
        manifest = json.loads(original)
        next(iter(manifest["files"].values()))["sha256"]="0"*64
        rt.write_json(a.manifest,manifest)
        with self.assertRaisesRegex(ValueError,"SHA-256"):
            first.main(a)
        a.manifest.write_bytes(original)
        first.main(a)
        path, meta=rt.panel(a.run_dir,"mleague",2020)
        self.assertEqual(meta["stats"]["kept"],1)
        self.assertEqual(third.draw(path,"mleague",2020,a)[0]["inclusion_probability"],1)

    def test_event_direction(self):
        rng=np.random.default_rng(42)
        groups=np.repeat(np.arange(3),4)
        rows=[]
        for t in (0,1):
            for i,j in zip(*np.triu_indices(12,k=1)):
                for k in range(40):
                    a,b=rng.choice(4,2,replace=False)
                    prob=.8 if groups[i]==0 and groups[j]!=0 and t else .5
                    rows.append((i,j,a,b,int(rng.random()<prob),t,k))
        for pair in (False,True):
            x,data,nf=event.design(np.array(rows),groups,0,2,pair)
            out=event.estimates(x,data,nf,["pre","post"],0,groups,pair,1e-5,np.ones(len(data)))
            self.assertGreater(out[1]["change_pp"],15)
            self.assertLess(out[1]["change_pp"],45)


if __name__ == "__main__":
    unittest.main()

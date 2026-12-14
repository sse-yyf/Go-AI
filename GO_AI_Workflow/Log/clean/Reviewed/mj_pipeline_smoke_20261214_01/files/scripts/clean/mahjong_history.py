"""Stage 1 supplement. Observed experience before each game, with incomplete histories explicit."""
import duckdb
import pyarrow.parquet as pq

from scripts.workflow import mj_runtime as rt


def main(args):
    build = rt.stamp([__file__], ["duckdb"])
    for name, years in rt.windows(args):
        if years != list(range(years[0],years[-1]+1)):
            raise ValueError("Experience requires contiguous years")
        paths, upstream, panels = [], {}, []
        for year in years:
            path, info = rt.panel(args.run_dir, name, year)
            if info["inputs"]["limit"] is not None:
                raise ValueError("Cannot build histories from --limit pilot files")
            paths.append(path)
            panels.append(info)
            upstream[str(year)]=rt.digest(info)
        rt.consistent(panels)
        folder = args.run_dir/"data/processed"/rt.SAMPLES[name]/"experience"/f"{years[0]}_{years[-1]}"
        inputs = dict(panels=upstream,build=build)
        if rt.check(folder,inputs):
            print("Verified, skipping",folder)
            continue
        with duckdb.connect(config={"threads":2,"memory_limit":args.memory}) as db:
            db.read_parquet([str(p) for p in paths]).project(
                "platform,year,game_id,seat,player_id,start_time,day_game_number,dan,rate"
            ).create_view("panel")
            print("Calculating observed histories",name,years[0],years[-1])
            db.execute("""
                CREATE TEMP VIEW history AS
                WITH a AS (
                    SELECT *,
                      cast(start_time AS DATE) AS game_date,
                      rank() OVER by_time - 1 AS experience_games,
                      count(*) OVER (PARTITION BY player_id,start_time,day_game_number)>1 AS ambiguous_time,
                      count(*) OVER (PARTITION BY player_id,year) AS n_games_year,
                      min(cast(start_time AS DATE)) OVER (PARTITION BY player_id) AS first_observed_date
                    FROM panel
                    WINDOW by_time AS (PARTITION BY player_id ORDER BY start_time,day_game_number)
                )
                SELECT *, game_date-first_observed_date AS days_since_entry,
                       CASE WHEN ambiguous_time THEN NULL
                            WHEN experience_games<20 THEN 1 WHEN experience_games<40 THEN 2
                            WHEN experience_games<60 THEN 3 WHEN experience_games<100 THEN 4
                            WHEN experience_games<200 THEN 5 WHEN experience_games<500 THEN 6 ELSE 7 END
                            AS experience_bin,
                       first_observed_date>=min(game_date) OVER ()+INTERVAL 2 YEAR AS has_two_year_lookback,
                       first_observed_date+365<=max(game_date) OVER () AS has_followup_window
                FROM a
            """)
            n=db.execute("SELECT count(*) FROM panel").fetchall()[0][0]
            with rt.atomic(folder/"history.parquet") as tmp:
                db.sql("SELECT * FROM history").write_parquet(str(tmp),compression="zstd")
                if pq.ParquetFile(tmp).metadata.num_rows!=n:
                    raise RuntimeError("History row count mismatch")
        rt.complete(folder,inputs,["history.parquet"],rows=n)


if __name__=="__main__":
    cli=rt.parser(__doc__)
    cli.add_argument("--memory",default="4GB")
    rt.launch(main,cli.parse_args())

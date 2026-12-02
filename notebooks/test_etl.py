from pathlib import Path
import polars as pl
from particle import InvalidParticle, Particle, ParticleNotFound
import numpy as np

DATA_DIR = "/mnt/shared/colliderml_sample/CERN__ColliderML-Release-1/"

# Locate downloaded parquet files
tracks_files = Path(f"{DATA_DIR}ttbar_pu0_tracks/data/ttbar_pu0_tracks/train-00000-of-01000.parquet")
particles_files = Path(f"{DATA_DIR}ttbar_pu0_particles/data/ttbar_pu0_particles/train-00000-of-01000.parquet")

tracks_raw = pl.read_parquet(tracks_files)
particles_raw = pl.read_parquet(particles_files)

print("=== 1. SCHEMAS ===")
print("Tracks:", tracks_raw.schema)
print("Particles:", particles_raw.schema)
print(f"Events: tracks={tracks_raw.height}, particles={particles_raw.height}\n")

# 2. Explode tracks (adjust column list if your schema has extra/renamed cols)
track_cols = [c for c in ["majority_particle_id", "d0", "z0", "phi", "theta", "qop", "hit_ids"] if c in tracks_raw.columns]
tracks = tracks_raw.select(["event_id"] + track_cols).explode(track_cols)

if "hit_ids" in tracks.columns:
    tracks = tracks.with_columns(pl.col("hit_ids").list.len().alias("n_hits")).drop("hit_ids")

# 3. Explode particles
particles = particles_raw.select(["event_id", "particle_id", "pdg_id"]).explode(["particle_id", "pdg_id"])

print("=== 2. ROW EXPANSION ===")
print(f"Exploded tracks:    {tracks.height:,} ({tracks.height / tracks_raw.height:.1f} tracks/event)")
print(f"Exploded particles: {particles.height:,} ({particles.height / particles_raw.height:.1f} particles/event)\n")

# 4. Join tracks -> truth particles
joined = tracks.join(
    particles,
    left_on=["event_id", "majority_particle_id"],
    right_on=["event_id", "particle_id"],
    how="inner",
).with_columns( # Derived columns btw;
    (pl.col("theta").sin() / pl.col("qop").abs()).alias("pt"),  # Transverse momentum: pt = abs(1/qop) * sin(theta);
    (-np.log(np.tan(pl.col("theta")/2))).alias("eta"),          # Pseudorapidity: eta = -ln(tan(theta/2));
    (abs(1/pl.col("qop")).alias("p")),                          # Total momentum: p = abs(1/qop);
)


def pdg_to_name(pid: int) -> str:
    try:
        return Particle.from_pdgid(pid).name
    except (ParticleNotFound, InvalidParticle):
        return f"unknown({pid})"


pdg_name_map = {
    pid: pdg_to_name(pid) for pid in joined["pdg_id"].drop_nulls().unique().to_list()
}
joined = joined.with_columns(
    pl.col("pdg_id")
    .replace_strict(pdg_name_map, default=None, return_dtype=pl.String)
    .alias("particle_name")
)

match_rate = 100 * joined.height / tracks.height
print("=== 3. JOIN QUALITY ===")
print(f"Matched tracks: {joined.height:,} / {tracks.height:,} ({match_rate:.2f}%)\n")

print("=== 4. TOP 10 PARTICLE SPECIES (pdg_id) ===")
print(
    joined.group_by(["pdg_id", "particle_name"])
    .len()
    .with_columns((pl.col("len") / joined.height * 100).round(2).alias("pct"))
    .sort("len", descending=True)
    .head(10)
)

print("\n=== 5. FEATURE SUMMARY ===")
feature_cols = [c for c in ["d0", "z0", "phi", "theta", "qop", "pt", "p", "eta", "n_hits"] if c in joined.columns]
print(joined.select(feature_cols).describe())

print(joined["particle_name"].unique().to_list())

print(len(joined))

# Filter only the most important particles;
ids = [211, -211, 321, -321, 2212, -2212, 11, -11]
joined = joined.filter(pl.col("pdg_id").is_in(ids))

print(joined["particle_name"].unique().to_list())
print (len(joined))

shite = joined.filter(pl.col("qop") == 0.0)
print(shite)

joined = joined.drop(["event_id", "majority_particle_id", "particle_name", "pdg_id"])
print(joined)
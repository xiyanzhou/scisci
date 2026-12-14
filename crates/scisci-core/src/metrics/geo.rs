//! Geographic team dispersion and remote-collaboration metrics (Lin, Frey & Wu 2023 *Nature*
//! 623:987-991, "Remote collaboration fuses fewer breakthrough ideas").
//!
//! Computes exact pairwise Haversine great-circle distances in kilometers over CSR-grouped
//! per-paper affiliation coordinates `(lat, lon)` in degrees. Identical locations within a paper
//! are collapsed into `(location, multiplicity)` pairs prior to pairwise evaluation, reducing
//! work from $O(m^2)$ to $O(k^2)$ ($k$ unique locations) and computing exact weighted medians
//! without expanding $\binom{m}{2}$ pairs in memory.

use rayon::prelude::*;

use crate::error::{Result, ScisciError};
use crate::metrics::validate_offsets;

/// IUGG / WGS-84 mean Earth radius $(2a + b) / 3$ in kilometers.
pub const EARTH_MEAN_RADIUS_KM: f64 = 6_371.008_8;

/// Minimum number of papers before Rayon parallelism is engaged.
const PAR_PAPER_THRESHOLD: usize = 64;

/// Criterion for determining whether a paper represents a remote collaboration (`is_remote`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RemoteMode {
    /// Remote iff `max_distance_km > remote_threshold_km` (Lin, Frey & Wu 2023 default).
    #[default]
    Max,
    /// Remote iff `mean_distance_km > remote_threshold_km`.
    Mean,
}

/// Configuration for [`geo_dispersion`] (Lin, Frey & Wu 2023 *Nature*).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeoDispersionConfig {
    /// Distance threshold in kilometers strictly above which a team is classified as remote
    /// (default: `10.0` km per Lin et al. 2023 main text; common sensitivity values include
    /// `0.0`, `1.0`, `5.0`, `10.0`, and `100.0`).
    pub remote_threshold_km: f64,
    /// Distance statistic compared against `remote_threshold_km` (default: [`RemoteMode::Max`]).
    pub remote_mode: RemoteMode,
    /// Earth radius in kilometers for the Haversine formula (default: [`EARTH_MEAN_RADIUS_KM`]).
    pub earth_radius_km: f64,
}

impl Default for GeoDispersionConfig {
    fn default() -> Self {
        Self {
            remote_threshold_km: 10.0,
            remote_mode: RemoteMode::Max,
            earth_radius_km: EARTH_MEAN_RADIUS_KM,
        }
    }
}

impl GeoDispersionConfig {
    fn validate(&self) -> Result<()> {
        if !self.remote_threshold_km.is_finite() || self.remote_threshold_km < 0.0 {
            return Err(ScisciError::InvalidInput(format!(
                "remote_threshold_km must be finite and >= 0, got {}",
                self.remote_threshold_km
            )));
        }
        if !self.earth_radius_km.is_finite() || self.earth_radius_km <= 0.0 {
            return Err(ScisciError::InvalidInput(format!(
                "earth_radius_km must be finite and > 0, got {}",
                self.earth_radius_km
            )));
        }
        Ok(())
    }
}

/// Flat columnar output of [`geo_dispersion`].
///
/// Papers with fewer than 2 valid coordinates encode distance statistics as `f64::NAN` and
/// `is_remote` as `None`.
#[derive(Debug, Clone, PartialEq)]
pub struct GeoDispersionResult {
    /// Mean pairwise great-circle distance in km (`f64::NAN` if `valid_points < 2`).
    pub mean_distance_km: Vec<f64>,
    /// Maximum pairwise great-circle distance in km (`f64::NAN` if `valid_points < 2`).
    pub max_distance_km: Vec<f64>,
    /// Minimum pairwise great-circle distance in km (`f64::NAN` if `valid_points < 2`).
    pub min_distance_km: Vec<f64>,
    /// Exact median (50th percentile) pairwise great-circle distance in km
    /// (`f64::NAN` if `valid_points < 2`).
    pub median_distance_km: Vec<f64>,
    /// Remote-collaboration indicator (`None` if `valid_points < 2`; `Some(false)` when all
    /// $\ge 2$ valid points are co-located).
    pub is_remote: Vec<Option<bool>>,
    /// Number of distinct valid `(lat, lon)` locations per paper.
    pub unique_locations: Vec<u32>,
    /// Total valid `(lat, lon)` observations (including co-located multiplicities) per paper.
    pub valid_points: Vec<u32>,
}

/// Compute exact Haversine great-circle distance in kilometers between two WGS-84 coordinates
/// `(lat1_deg, lon1_deg)` and `(lat2_deg, lon2_deg)` using [`EARTH_MEAN_RADIUS_KM`].
#[inline]
pub fn haversine_km(lat1_deg: f64, lon1_deg: f64, lat2_deg: f64, lon2_deg: f64) -> f64 {
    haversine_km_with_radius(lat1_deg, lon1_deg, lat2_deg, lon2_deg, EARTH_MEAN_RADIUS_KM)
}

/// Compute exact Haversine great-circle distance in kilometers using a custom Earth radius.
#[inline]
pub fn haversine_km_with_radius(
    lat1_deg: f64,
    lon1_deg: f64,
    lat2_deg: f64,
    lon2_deg: f64,
    radius_km: f64,
) -> f64 {
    let phi1 = lat1_deg.to_radians();
    let phi2 = lat2_deg.to_radians();
    let dphi = (lat2_deg - lat1_deg).to_radians();
    let dlam = (lon2_deg - lon1_deg).to_radians();
    let sin_dphi = (0.5 * dphi).sin();
    let sin_dlam = (0.5 * dlam).sin();
    let a = (sin_dphi * sin_dphi + phi1.cos() * phi2.cos() * sin_dlam * sin_dlam).clamp(0.0, 1.0);
    2.0 * radius_km * a.sqrt().asin()
}

/// Precomputed unique coordinate entry for fast $O(k^2)$ pairwise Haversine evaluation.
#[derive(Clone, Copy)]
struct UniqueLocation {
    lat_rad: f64,
    lon_rad: f64,
    cos_lat: f64,
    count: u64,
}

#[derive(Default)]
struct GeoScratch {
    coords: Vec<(f64, f64)>,
    unique: Vec<UniqueLocation>,
    dist_pairs: Vec<(f64, u64)>,
}

struct PaperGeoRow {
    mean_distance_km: f64,
    max_distance_km: f64,
    min_distance_km: f64,
    median_distance_km: f64,
    is_remote: Option<bool>,
    unique_locations: u32,
    valid_points: u32,
}

/// Exact linear-interpolation median (`q = 0.50`) over sorted `(distance, multiplicity)` pairs.
#[inline]
fn weighted_median(sorted_pairs: &[(f64, u64)], total_count: u64) -> f64 {
    debug_assert!(total_count >= 1);
    if total_count == 1 {
        return sorted_pairs[0].0;
    }
    let pos = 0.5 * ((total_count - 1) as f64);
    let lo_rank = pos.floor() as u64;
    let hi_rank = pos.ceil() as u64;
    let frac = pos - (lo_rank as f64);

    let mut cum: u64 = 0;
    let mut v_lo = sorted_pairs[0].0;
    let mut v_hi = sorted_pairs[sorted_pairs.len() - 1].0;
    let mut found_lo = false;

    for &(val, mult) in sorted_pairs {
        let next_cum = cum + mult;
        if !found_lo && lo_rank < next_cum {
            v_lo = val;
            found_lo = true;
        }
        if hi_rank < next_cum {
            v_hi = val;
            break;
        }
        cum = next_cum;
    }

    v_lo + frac * (v_hi - v_lo)
}

#[inline]
fn canonicalize_coord(lat: f64, lon: f64) -> Option<(f64, f64)> {
    if !lat.is_finite() || !lon.is_finite() || lat.abs() > 90.0 || lon.abs() > 180.0 {
        return None;
    }
    let lat_c = if lat == 0.0 { 0.0 } else { lat };
    let lon_c = if lat_c.abs() == 90.0 || lon == 0.0 {
        0.0
    } else if lon == -180.0 {
        180.0
    } else {
        lon
    };
    Some((lat_c, lon_c))
}

fn eval_paper_geo(
    lats: &[f64],
    lons: &[f64],
    config: &GeoDispersionConfig,
    scratch: &mut GeoScratch,
) -> PaperGeoRow {
    scratch.coords.clear();
    for (&lat, &lon) in lats.iter().zip(lons.iter()) {
        if let Some(c) = canonicalize_coord(lat, lon) {
            scratch.coords.push(c);
        }
    }

    let m = scratch.coords.len();
    if m == 0 {
        return PaperGeoRow {
            mean_distance_km: f64::NAN,
            max_distance_km: f64::NAN,
            min_distance_km: f64::NAN,
            median_distance_km: f64::NAN,
            is_remote: None,
            unique_locations: 0,
            valid_points: 0,
        };
    }

    // Sort canonical valid coordinates to collapse duplicates into multiplicities.
    scratch
        .coords
        .sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));

    scratch.unique.clear();
    let mut i = 0usize;
    while i < m {
        let (lat, lon) = scratch.coords[i];
        let mut end = i + 1;
        while end < m && scratch.coords[end].0 == lat && scratch.coords[end].1 == lon {
            end += 1;
        }
        let lat_rad = lat.to_radians();
        scratch.unique.push(UniqueLocation {
            lat_rad,
            lon_rad: lon.to_radians(),
            cos_lat: lat_rad.cos(),
            count: (end - i) as u64,
        });
        i = end;
    }

    let k = scratch.unique.len();
    if m < 2 {
        return PaperGeoRow {
            mean_distance_km: f64::NAN,
            max_distance_km: f64::NAN,
            min_distance_km: f64::NAN,
            median_distance_km: f64::NAN,
            is_remote: None,
            unique_locations: k as u32,
            valid_points: m as u32,
        };
    }

    if k == 1 {
        return PaperGeoRow {
            mean_distance_km: 0.0,
            max_distance_km: 0.0,
            min_distance_km: 0.0,
            median_distance_km: 0.0,
            is_remote: Some(false),
            unique_locations: 1,
            valid_points: m as u32,
        };
    }

    let total_pairs: u64 = (m as u64) * ((m - 1) as u64) / 2;
    scratch.dist_pairs.clear();

    let mut colocated_pairs: u64 = 0;
    for loc in &scratch.unique {
        if loc.count >= 2 {
            colocated_pairs += loc.count * (loc.count - 1) / 2;
        }
    }

    let mut min_dist = f64::INFINITY;
    let mut max_dist = 0.0_f64;
    let mut sum_dist = 0.0_f64;

    if colocated_pairs > 0 {
        scratch.dist_pairs.push((0.0, colocated_pairs));
        min_dist = 0.0;
    }

    let two_r = 2.0 * config.earth_radius_km;
    for a in 0..k {
        let la = scratch.unique[a];
        for b in (a + 1)..k {
            let lb = scratch.unique[b];
            let sin_dphi = (0.5 * (lb.lat_rad - la.lat_rad)).sin();
            let sin_dlam = (0.5 * (lb.lon_rad - la.lon_rad)).sin();
            let h = (sin_dphi * sin_dphi + la.cos_lat * lb.cos_lat * sin_dlam * sin_dlam)
                .clamp(0.0, 1.0);
            let dist = two_r * h.sqrt().asin();
            let mult = la.count * lb.count;
            sum_dist += dist * (mult as f64);
            if dist < min_dist {
                min_dist = dist;
            }
            if dist > max_dist {
                max_dist = dist;
            }
            scratch.dist_pairs.push((dist, mult));
        }
    }

    let mean_dist = sum_dist / (total_pairs as f64);
    scratch
        .dist_pairs
        .sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let median_dist = weighted_median(&scratch.dist_pairs, total_pairs);

    let threshold_stat = match config.remote_mode {
        RemoteMode::Max => max_dist,
        RemoteMode::Mean => mean_dist,
    };
    let is_remote = Some(threshold_stat > config.remote_threshold_km);

    PaperGeoRow {
        mean_distance_km: mean_dist,
        max_distance_km: max_dist,
        min_distance_km: min_dist,
        median_distance_km: median_dist,
        is_remote,
        unique_locations: k as u32,
        valid_points: m as u32,
    }
}

/// Compute geographic team dispersion metrics across CSR-grouped papers in parallel via Rayon.
///
/// - `offsets`: monotonic CSR offsets of length `n_papers + 1` indexing into `latitudes` and
///   `longitudes`.
/// - `latitudes` / `longitudes`: flat coordinate arrays in decimal degrees (`[-90, 90]` and
///   `[-180, 180]`); non-finite or out-of-range coordinates are silently ignored per paper.
/// - `config`: [`GeoDispersionConfig`] controlling the remote threshold, comparison mode, and
///   Earth radius.
pub fn geo_dispersion(
    offsets: &[u64],
    latitudes: &[f64],
    longitudes: &[f64],
    config: &GeoDispersionConfig,
) -> Result<GeoDispersionResult> {
    config.validate()?;
    if latitudes.len() != longitudes.len() {
        return Err(ScisciError::InvalidInput(format!(
            "latitudes length ({}) does not match longitudes length ({})",
            latitudes.len(),
            longitudes.len()
        )));
    }
    let n_papers = validate_offsets(offsets, latitudes.len())?;
    if n_papers == 0 {
        return Ok(GeoDispersionResult {
            mean_distance_km: Vec::new(),
            max_distance_km: Vec::new(),
            min_distance_km: Vec::new(),
            median_distance_km: Vec::new(),
            is_remote: Vec::new(),
            unique_locations: Vec::new(),
            valid_points: Vec::new(),
        });
    }

    let rows: Vec<PaperGeoRow> = if n_papers >= PAR_PAPER_THRESHOLD {
        (0..n_papers)
            .into_par_iter()
            .map_init(GeoScratch::default, |scratch, i| {
                let s = offsets[i] as usize;
                let e = offsets[i + 1] as usize;
                eval_paper_geo(&latitudes[s..e], &longitudes[s..e], config, scratch)
            })
            .collect()
    } else {
        let mut scratch = GeoScratch::default();
        (0..n_papers)
            .map(|i| {
                let s = offsets[i] as usize;
                let e = offsets[i + 1] as usize;
                eval_paper_geo(&latitudes[s..e], &longitudes[s..e], config, &mut scratch)
            })
            .collect()
    };

    let mut mean_distance_km = Vec::with_capacity(n_papers);
    let mut max_distance_km = Vec::with_capacity(n_papers);
    let mut min_distance_km = Vec::with_capacity(n_papers);
    let mut median_distance_km = Vec::with_capacity(n_papers);
    let mut is_remote = Vec::with_capacity(n_papers);
    let mut unique_locations = Vec::with_capacity(n_papers);
    let mut valid_points = Vec::with_capacity(n_papers);

    for row in rows {
        mean_distance_km.push(row.mean_distance_km);
        max_distance_km.push(row.max_distance_km);
        min_distance_km.push(row.min_distance_km);
        median_distance_km.push(row.median_distance_km);
        is_remote.push(row.is_remote);
        unique_locations.push(row.unique_locations);
        valid_points.push(row.valid_points);
    }

    Ok(GeoDispersionResult {
        mean_distance_km,
        max_distance_km,
        min_distance_km,
        median_distance_km,
        is_remote,
        unique_locations,
        valid_points,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f64, b: f64, eps: f64) -> bool {
        (a - b).abs() <= eps
    }

    #[test]
    fn test_haversine_nyc_london_and_antipodes() {
        // New York City (40.7128, -74.0060) <-> London (51.5074, -0.1278): ~5570.22 km
        let d_nyc_lon = haversine_km(40.7128, -74.0060, 51.5074, -0.1278);
        assert!(
            (d_nyc_lon - 5570.22).abs() < 1.0,
            "NYC-London distance was {d_nyc_lon} km"
        );
        // Same point -> exact 0.0
        assert_eq!(haversine_km(40.7128, -74.0060, 40.7128, -74.0060), 0.0);
        // Exact antipodes -> pi * R
        let d_antipode = haversine_km(0.0, 0.0, 0.0, 180.0);
        assert!(approx_eq(
            d_antipode,
            std::f64::consts::PI * EARTH_MEAN_RADIUS_KM,
            1e-9
        ));
        // Quarter meridian (equator to North Pole) -> (pi / 2) * R
        let d_pole = haversine_km(0.0, 0.0, 90.0, 0.0);
        assert!(approx_eq(
            d_pole,
            std::f64::consts::FRAC_PI_2 * EARTH_MEAN_RADIUS_KM,
            1e-9
        ));
    }

    #[test]
    fn test_geo_dispersion_colocated_multiplicities_and_remote_modes() {
        // Paper 0: 3 co-located authors in NYC -> all distances 0.0, is_remote=Some(false), unique=1
        // Paper 1: NYC + London -> mean=max=min=median=~5570.22 km, is_remote=Some(true), unique=2
        // Paper 2: 3 authors at NYC + 1 author at London (m=4 -> C(4,2)=6 pairs: 3 zero pairs, 3 d pairs)
        //          -> mean = 0.5*d, median = average of 3rd (0) and 4th (d) = 0.5*d, min = 0.0, max = d
        // Paper 3: 1 valid point + 2 invalid points (NaN and lat=95.0) -> m=1 -> all NaN, is_remote=None
        // Paper 4: empty -> unique=0, valid=0, all NaN, is_remote=None
        // Paper 5: 2 nearby points ~5.56 km apart (0, 0) and (0, 0.05) -> remote under threshold=1.0, not under 10.0
        let nyc = (40.7128, -74.0060);
        let lon = (51.5074, -0.1278);
        let d_nl = haversine_km(nyc.0, nyc.1, lon.0, lon.1);

        let offsets = [0_u64, 3, 5, 9, 12, 12, 14];
        let lats = [
            nyc.0,
            nyc.0,
            nyc.0, // p0
            nyc.0,
            lon.0, // p1
            nyc.0,
            lon.0,
            nyc.0,
            nyc.0, // p2
            nyc.0,
            f64::NAN,
            95.0, // p3
            // p4 empty
            0.0,
            0.0, // p5
        ];
        let lons = [
            nyc.1, nyc.1, nyc.1, // p0
            nyc.1, lon.1, // p1
            nyc.1, lon.1, nyc.1, nyc.1, // p2
            nyc.1, 0.0, 0.0, // p3
            // p4 empty
            0.0, 0.05, // p5 (~5.56 km)
        ];

        let res = geo_dispersion(&offsets, &lats, &lons, &GeoDispersionConfig::default()).unwrap();

        // p0: co-located
        assert_eq!(res.unique_locations[0], 1);
        assert_eq!(res.valid_points[0], 3);
        assert_eq!(res.mean_distance_km[0], 0.0);
        assert_eq!(res.max_distance_km[0], 0.0);
        assert_eq!(res.min_distance_km[0], 0.0);
        assert_eq!(res.median_distance_km[0], 0.0);
        assert_eq!(res.is_remote[0], Some(false));

        // p1: NYC - London
        assert_eq!(res.unique_locations[1], 2);
        assert_eq!(res.valid_points[1], 2);
        assert!(approx_eq(res.mean_distance_km[1], d_nl, 1e-9));
        assert!(approx_eq(res.max_distance_km[1], d_nl, 1e-9));
        assert!(approx_eq(res.min_distance_km[1], d_nl, 1e-9));
        assert!(approx_eq(res.median_distance_km[1], d_nl, 1e-9));
        assert_eq!(res.is_remote[1], Some(true));

        // p2: 3 NYC + 1 London -> 3 zeros, 3 d_nl
        assert_eq!(res.unique_locations[2], 2);
        assert_eq!(res.valid_points[2], 4);
        assert!(approx_eq(res.mean_distance_km[2], 0.5 * d_nl, 1e-9));
        assert!(approx_eq(res.median_distance_km[2], 0.5 * d_nl, 1e-9));
        assert!(approx_eq(res.min_distance_km[2], 0.0, 1e-12));
        assert!(approx_eq(res.max_distance_km[2], d_nl, 1e-9));
        assert_eq!(res.is_remote[2], Some(true));

        // p3: single valid point after filtering invalid coords
        assert_eq!(res.unique_locations[3], 1);
        assert_eq!(res.valid_points[3], 1);
        assert!(res.mean_distance_km[3].is_nan());
        assert!(res.median_distance_km[3].is_nan());
        assert_eq!(res.is_remote[3], None);

        // p4: empty
        assert_eq!(res.unique_locations[4], 0);
        assert_eq!(res.valid_points[4], 0);
        assert!(res.max_distance_km[4].is_nan());
        assert_eq!(res.is_remote[4], None);

        // p5: ~5.56 km < 10.0 km default threshold -> not remote
        assert_eq!(res.is_remote[5], Some(false));

        // With threshold = 0.0 -> p5 is remote, p0 stays false
        let res_zero = geo_dispersion(
            &offsets,
            &lats,
            &lons,
            &GeoDispersionConfig {
                remote_threshold_km: 0.0,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(res_zero.is_remote[0], Some(false));
        assert_eq!(res_zero.is_remote[5], Some(true));

        // With RemoteMode::Mean and threshold = 3000 km -> p1 (mean ~5570) true, p2 (mean ~2785) false
        let res_mean = geo_dispersion(
            &offsets,
            &lats,
            &lons,
            &GeoDispersionConfig {
                remote_threshold_km: 3000.0,
                remote_mode: RemoteMode::Mean,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(res_mean.is_remote[1], Some(true));
        assert_eq!(res_mean.is_remote[2], Some(false));
    }

    #[test]
    fn test_geo_dispersion_parallel_and_validation() {
        // Trigger Rayon parallel path (>= 64 papers) and test negative-zero / antimeridian collapse.
        let n_papers = 80usize;
        let mut offsets = vec![0_u64];
        let mut lats = Vec::new();
        let mut lons = Vec::new();
        for i in 0..n_papers {
            if i % 2 == 0 {
                // (-0.0, -180.0) and (0.0, 180.0) must collapse to 1 unique location with dist 0
                lats.extend_from_slice(&[-0.0, 0.0]);
                lons.extend_from_slice(&[-180.0, 180.0]);
            } else {
                // (0, 0), (0, 1), (0, 2) -> pairwise dists [d1, d1, d2] -> median = d1
                lats.extend_from_slice(&[0.0, 0.0, 0.0]);
                lons.extend_from_slice(&[0.0, 1.0, 2.0]);
            }
            offsets.push(lats.len() as u64);
        }
        let d1 = haversine_km(0.0, 0.0, 0.0, 1.0);
        let d2 = haversine_km(0.0, 0.0, 0.0, 2.0);
        let res = geo_dispersion(&offsets, &lats, &lons, &GeoDispersionConfig::default()).unwrap();
        for i in 0..n_papers {
            if i % 2 == 0 {
                assert_eq!(res.unique_locations[i], 1);
                assert_eq!(res.mean_distance_km[i], 0.0);
                assert_eq!(res.is_remote[i], Some(false));
            } else {
                assert_eq!(res.unique_locations[i], 3);
                assert!(approx_eq(res.median_distance_km[i], d1, 1e-9));
                assert!(approx_eq(
                    res.mean_distance_km[i],
                    (2.0 * d1 + d2) / 3.0,
                    1e-9
                ));
                assert!(approx_eq(res.max_distance_km[i], d2, 1e-9));
                assert_eq!(res.is_remote[i], Some(true));
            }
        }

        // Validation errors
        assert!(geo_dispersion(&[0, 1], &[0.0], &[], &GeoDispersionConfig::default()).is_err());
        assert!(geo_dispersion(
            &[0],
            &[],
            &[],
            &GeoDispersionConfig {
                remote_threshold_km: -1.0,
                ..Default::default()
            }
        )
        .is_err());
        assert!(geo_dispersion(
            &[0],
            &[],
            &[],
            &GeoDispersionConfig {
                earth_radius_km: 0.0,
                ..Default::default()
            }
        )
        .is_err());
    }
}

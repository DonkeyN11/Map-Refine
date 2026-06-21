#!/usr/bin/env python3
"""
Binary Bayes Filter for Road Network Topology Repair
=====================================================

Core module implementing the trustworthiness-driven map repair framework.

Theory
------
For each road segment s_i, maintain log-odds belief L_i = log(theta_i / (1 - theta_i)).
When a trajectory passes near a segment, combine CaMM trustworthiness (tw)
and satellite-derived road probability (p_sat) into a log-odds update:

    L_i += log(tw * p_sat / ((1 - tw) * (1 - p_sat))) - L_0

where L_0 = log(theta_0 / (1 - theta_0)) is the prior log-odds.

Note on spatial weighting (psi)
--------------------------------
Earlier formulations included a spatial proximity weight psi = exp(-d^2 / 2*sigma^2)
to downweight observations far from a segment. This weight is now redundant: CaMM's
emission probability already models GPS-to-road geometry through a full covariance
matrix Sigma_t (multivariate Gaussian with directional uncertainty), so psi is folded
into the trustworthiness metric. The BBF only combines tw (from CaMM) and p_sat
(from satellite image segmentation). See BinaryBayesFilter.spatial_weight() which
is kept only for backward compatibility.

Reference
---------
Thrun, Burgard, Fox. "Probabilistic Robotics", Ch. 9 (Occupancy Grid Mapping).
MIT Press, 2005.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Callable

import numpy as np
import numpy.typing as npt

# Optional dependencies — degrade gracefully
try:
    import shapely.geometry as geom
    import shapely.ops as ops
    from shapely.strtree import STRtree
    HAVE_SHAPELY = True
except ImportError:
    HAVE_SHAPELY = False

try:
    import networkx as nx
    HAVE_NETWORKX = True
except ImportError:
    HAVE_NETWORKX = False

try:
    import torch
    import torch.nn.functional as F
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

try:
    import segmentation_models_pytorch as smp
    HAVE_SMP = True
except ImportError:
    HAVE_SMP = False

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logger = logging.getLogger("bbf")
if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


# ===================================================================
# Constants
# ===================================================================
_EPS: float = 1e-12          # numerical stability
_EARTH_RADIUS_M: float = 6_371_000.0
_DEFAULT_SIGMA: float = 15.0  # spatial proximity sigma (metres)
_DEFAULT_PRIOR: float = 0.5   # default prior road existence probability

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def haversine_distance(lat1: float, lon1: float,
                       lat2: float, lon2: float) -> float:
    """Great-circle distance in metres between two WGS84 points.

    Args:
        lat1, lon1: First point in decimal degrees.
        lat2, lon2: Second point in decimal degrees.

    Returns:
        Distance in metres.
    """
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2.0) ** 2
         + math.cos(math.radians(lat1))
         * math.cos(math.radians(lat2))
         * math.sin(dlon / 2.0) ** 2)
    return _EARTH_RADIUS_M * 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def _sigmoid(log_odds: float) -> float:
    """Convert log-odds to probability.

    Args:
        log_odds: Log-odds value (unbounded).

    Returns:
        Probability in [0, 1].
    """
    if log_odds >= 0:
        z = math.exp(-log_odds)
        return 1.0 / (1.0 + z)
    else:
        z = math.exp(log_odds)
        return z / (1.0 + z)


def _log_odds(prob: float) -> float:
    """Convert probability to log-odds.

    Args:
        prob: Probability in [0, 1].

    Returns:
        Log-odds (unbounded).
    """
    prob = np.clip(prob, _EPS, 1.0 - _EPS)
    return math.log(prob / (1.0 - prob))


def _clamp_log_odds(L: float, bound: float = 50.0) -> float:
    """Clamp log-odds to avoid numerical overflow.

    Args:
        L: Log-odds value.
        bound: Symmetric bound (default 50 → probability ~1 - 1e-22).

    Returns:
        Clamped log-odds.
    """
    return max(-bound, min(bound, L))


# ===================================================================
# RoadSegment
# ===================================================================

@dataclass
class RoadSegment:
    """A single road segment with Bayesian belief state.

    Attributes:
        id: Unique segment identifier.
        geometry: List of (lat, lon) tuples defining the segment centerline.
        prior_log_odds: Log-odds of road existence prior to any observation.
        log_odds: Current log-odds belief (initialised to prior_log_odds).
        history: Ordered list of (tw, p_sat) per update step.
    """
    id: str
    geometry: List[Tuple[float, float]]
    prior_log_odds: float = field(default_factory=lambda: _log_odds(_DEFAULT_PRIOR))
    log_odds: float = field(default=None)  # type: ignore[assignment]
    history: List[Tuple[float, float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.log_odds is None:
            self.log_odds = self.prior_log_odds
        if len(self.geometry) < 1:
            raise ValueError(f"Segment {self.id} has empty geometry")
        # Validate coordinates
        for i, (lat, lon) in enumerate(self.geometry):
            if not (-90.0 <= lat <= 90.0):
                raise ValueError(f"Segment {self.id}, point {i}: lat {lat} out of range")
            if not (-180.0 <= lon <= 180.0):
                raise ValueError(f"Segment {self.id}, point {i}: lon {lon} out of range")

    # -- Properties ----------------------------------------------------------

    @property
    def posterior(self) -> float:
        """Current posterior probability of road existence."""
        return _sigmoid(self.log_odds)

    @property
    def prior(self) -> float:
        """Prior probability of road existence."""
        return _sigmoid(self.prior_log_odds)

    @property
    def num_updates(self) -> int:
        """Number of update steps applied."""
        return len(self.history)

    # -- Distance queries ----------------------------------------------------

    def nearest_distance(self, lat: float, lon: float) -> float:
        """Minimum great-circle distance from a point to this segment.

        Args:
            lat, lon: Query point in decimal degrees.

        Returns:
            Distance in metres.
        """
        if len(self.geometry) == 1:
            return haversine_distance(lat, lon,
                                      self.geometry[0][0], self.geometry[0][1])

        # Compute minimum distance to each sub-segment
        min_dist = float("inf")
        for i in range(len(self.geometry) - 1):
            d = _point_to_segment_distance(
                lat, lon,
                self.geometry[i][0], self.geometry[i][1],
                self.geometry[i + 1][0], self.geometry[i + 1][1],
            )
            if d < min_dist:
                min_dist = d
        return min_dist

    # -- Bayesian update -----------------------------------------------------

    def update(self, tw: float, p_sat: float) -> float:
        """Apply one BBF update step from a trajectory observation.

        The update equation:

            L_i += log(tw * p_sat / ((1 - tw) * (1 - p_sat))) - L_0

        Note: Spatial proximity weighting psi is intentionally omitted.
        CaMM's emission probability already models GPS-to-road geometry
        through a full covariance matrix (multivariate Gaussian with
        directional uncertainty), so psi is folded into tw and does not
        need a separate factor.

        Args:
            tw: CaMM trustworthiness [0, 1]. Domain trust in the observation;
                already encodes geometric proximity via CaMM's covariance.
            p_sat: Satellite-derived road existence probability [0, 1] at
                   the trajectory point.

        Returns:
            Log-odds delta applied this step.
        """
        # Numerical safeguards
        tw = float(np.clip(tw, _EPS, 1.0 - _EPS))
        p_sat = float(np.clip(p_sat, _EPS, 1.0 - _EPS))

        # Observation log-likelihood ratio
        numerator = tw * p_sat
        denominator = (1.0 - tw) * (1.0 - p_sat)
        lomeas = math.log(max(numerator, _EPS) / max(denominator, _EPS))

        delta = lomeas - self.prior_log_odds
        self.log_odds = _clamp_log_odds(self.log_odds + delta)
        self.history.append((tw, p_sat))
        return delta

    # -- Serialisation -------------------------------------------------------

    def to_dict(self) -> Dict:
        """Serialise to JSON-compatible dict."""
        return {
            "id": self.id,
            "geometry": self.geometry,
            "prior_log_odds": self.prior_log_odds,
            "log_odds": self.log_odds,
            "posterior": self.posterior,
            "num_updates": self.num_updates,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> RoadSegment:
        """Deserialise from dict.

        Handles backward compatibility: if history entries are 3-tuples
        (old format with psi), the psi element is dropped.
        """
        raw_history: List = data.get("history", [])
        history: List[Tuple[float, float]] = []
        for h in raw_history:
            t = tuple(h)
            if len(t) >= 3:
                # Old format: (tw, psi, p_sat) — drop psi
                history.append((t[0], t[2]))
            else:
                history.append((t[0], t[1]))
        return cls(
            id=data["id"],
            geometry=[tuple(p) for p in data["geometry"]],
            prior_log_odds=data.get("prior_log_odds", _log_odds(_DEFAULT_PRIOR)),
            log_odds=data.get("log_odds", None),
            history=history,
        )


def _point_to_segment_distance(
    plat: float, plon: float,
    l1lat: float, l1lon: float,
    l2lat: float, l2lon: float,
) -> float:
    """Distance in metres from point P to great-circle segment L1-L2.

    Uses cross-track distance approximation — accurate for short segments
    (< 100 km) typical of urban road networks.

    Args:
        plat, plon: Query point (degrees).
        l1lat, l1lon: Segment start (degrees).
        l2lat, l2lon: Segment end (degrees).

    Returns:
        Minimum distance in metres.
    """
    # Convert to radians
    plat_r, plon_r = math.radians(plat), math.radians(plon)
    l1lat_r, l1lon_r = math.radians(l1lat), math.radians(l1lon)
    l2lat_r, l2lon_r = math.radians(l2lat), math.radians(l2lon)

    # Bearing from L1 to L2
    dlon12 = l2lon_r - l1lon_r
    theta12 = math.atan2(
        math.sin(dlon12) * math.cos(l2lat_r),
        math.cos(l1lat_r) * math.sin(l2lat_r)
        - math.sin(l1lat_r) * math.cos(l2lat_r) * math.cos(dlon12),
    )

    # Bearing from L1 to P
    dlon1p = plon_r - l1lon_r
    theta1p = math.atan2(
        math.sin(dlon1p) * math.cos(plat_r),
        math.cos(l1lat_r) * math.sin(plat_r)
        - math.sin(l1lat_r) * math.cos(plat_r) * math.cos(dlon1p),
    )

    # Angular distance from P to L1
    dsigma = math.acos(
        max(-1.0, min(1.0,
            math.sin(l1lat_r) * math.sin(plat_r)
            + math.cos(l1lat_r) * math.cos(plat_r) * math.cos(dlon1p)))
    )

    # Cross-track distance
    cross = math.asin(max(-1.0, min(1.0,
                       math.sin(dsigma) * math.sin(theta1p - theta12))))
    cross_dist = _EARTH_RADIUS_M * abs(cross)

    # Along-track distance
    along = math.acos(max(-1.0, min(1.0,
                        math.cos(dsigma) / max(math.cos(cross), _EPS))))
    along_dist = _EARTH_RADIUS_M * along

    # Check if projection falls within segment bounds
    seg_length = haversine_distance(l1lat, l1lon, l2lat, l2lon)
    if along_dist < 0 or along_dist > seg_length:
        # Perpendicular falls outside segment → return endpoint distance
        return min(haversine_distance(plat, plon, l1lat, l1lon),
                   haversine_distance(plat, plon, l2lat, l2lon))

    return cross_dist


# ===================================================================
# SatellitePrior
# ===================================================================

class SatellitePrior:
    """Wrapper around a SMP U-Net road segmentation model.

    Converts lat/lon queries to pixel coordinates in a satellite tile,
    runs inference, and returns road existence probability.

    Supports a synthetic (fallback) mode when no model checkpoint is
    available, returning heuristic p_road values.

    Attributes:
        model: Loaded SMP U-Net model or None in fallback mode.
        device: torch device for inference.
        tile_bounds: (lat_min, lon_min, lat_max, lon_max) in degrees.
        tile_size: (height, width) in pixels.
        fallback: Whether operating in synthetic fallback mode.
        fallback_fn: Optional callable (lat, lon) → p_road override.
    """

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        tile_bounds: Optional[Tuple[float, float, float, float]] = None,
        tile_size: Tuple[int, int] = (512, 512),
        device: str = "cpu",
        fallback_fn: Optional[Callable[[float, float], float]] = None,
    ) -> None:
        """Initialise the satellite prior model.

        Args:
            checkpoint_path: Path to .pth checkpoint. If None, use fallback.
            tile_bounds: (lat_min, lon_min, lat_max, lon_max) of satellite
                         tile. Required for coordinate transform.
            tile_size: Tile dimensions (height, width) in pixels.
            device: torch device string.
            fallback_fn: Custom fallback (lat, lon) → p_road. If None and no
                         checkpoint, returns a constant 0.5.
        """
        self.tile_bounds = tile_bounds
        self.tile_size = tile_size
        self.device = torch.device(device) if HAVE_TORCH else "cpu"
        self.model = None
        self.fallback = True
        self.fallback_fn = fallback_fn

        if checkpoint_path and HAVE_TORCH and HAVE_SMP:
            if os.path.isfile(checkpoint_path):
                self._load_model(checkpoint_path)
                self.fallback = False
                logger.info("SatellitePrior: loaded model from %s", checkpoint_path)
            else:
                logger.warning(
                    "SatellitePrior: checkpoint %s not found — using fallback",
                    checkpoint_path,
                )

        if self.fallback:
            logger.info(
                "SatellitePrior: operating in fallback mode (p_road = %.1f)",
                0.5 if fallback_fn is None else -1,
            )

    # -- Model loading -------------------------------------------------------

    def _load_model(self, path: str) -> None:
        """Load SMP U-Net checkpoint.

        Args:
            path: Path to .pth checkpoint file.
        """
        try:
            arch = "Unet"
            encoder = "efficientnet-b0"
            in_channels = 3
            classes = 1

            model_fn = getattr(smp, arch, None)
            if model_fn is None:
                raise ImportError(f"smp.{arch} not found")

            self.model = model_fn(
                encoder_name=encoder,
                in_channels=in_channels,
                classes=classes,
                encoder_weights=None,  # We load our own weights
            )

            state = torch.load(path, map_location=self.device, weights_only=True)
            # Handle different checkpoint formats
            if isinstance(state, dict) and "model_state_dict" in state:
                self.model.load_state_dict(state["model_state_dict"])
            elif isinstance(state, dict) and "state_dict" in state:
                self.model.load_state_dict(state["state_dict"])
            else:
                self.model.load_state_dict(state)

            self.model.to(self.device)
            self.model.eval()
        except Exception as exc:
            logger.error("SatellitePrior: model load failed: %s", exc)
            self.model = None
            self.fallback = True

    # -- Coordinate transform ------------------------------------------------

    def _latlon_to_pixel(self, lat: float, lon: float) -> Tuple[int, int]:
        """Convert WGS84 coordinates to pixel indices in the satellite tile.

        Uses linear interpolation within tile_bounds.

        Args:
            lat, lon: Query in decimal degrees.

        Returns:
            (row, col) pixel coordinates.

        Raises:
            ValueError: If tile_bounds not set or query out of bounds.
        """
        if self.tile_bounds is None:
            raise ValueError("tile_bounds not set — cannot convert lat/lon to pixel")

        lat_min, lon_min, lat_max, lon_max = self.tile_bounds

        if not (lat_min <= lat <= lat_max and lon_min <= lon <= lon_max):
            raise ValueError(
                f"({lat}, {lon}) outside tile bounds "
                f"({lat_min}, {lon_min}) — ({lat_max}, {lon_max})"
            )

        row = int((lat_max - lat) / (lat_max - lat_min) * (self.tile_size[0] - 1))
        col = int((lon - lon_min) / (lon_max - lon_min) * (self.tile_size[1] - 1))
        return max(0, min(row, self.tile_size[0] - 1)), \
            max(0, min(col, self.tile_size[1] - 1))

    # -- Query ---------------------------------------------------------------

    def query(self, lat: float, lon: float) -> float:
        """Query road existence probability at a WGS84 coordinate.

        Args:
            lat, lon: Query point in decimal degrees.

        Returns:
            p_road in [0, 1].
        """
        if self.fallback:
            if self.fallback_fn is not None:
                return float(self.fallback_fn(lat, lon))
            return 0.5  # neutral prior

        try:
            return self._model_query(lat, lon)
        except Exception as exc:
            logger.warning("SatellitePrior query failed (%s) — returning 0.5", exc)
            return 0.5

    def query_batch(self, points: Sequence[Tuple[float, float]]) -> np.ndarray:
        """Batch query multiple points.

        Args:
            points: Sequence of (lat, lon) tuples.

        Returns:
            Array of p_road values, shape (N,).
        """
        if self.fallback:
            return np.array([self.query(lat, lon) for lat, lon in points],
                            dtype=np.float64)

        # Convert all to pixel coords
        rows, cols = [], []
        valid_idx = []
        for i, (lat, lon) in enumerate(points):
            try:
                r, c = self._latlon_to_pixel(lat, lon)
                rows.append(r)
                cols.append(c)
                valid_idx.append(i)
            except (ValueError, IndexError):
                pass

        if not rows:
            return np.full(len(points), 0.5, dtype=np.float64)

        # Model inference
        try:
            with torch.no_grad():
                # Create a dummy tile image (zeros = black, which the model
                # will interpret as "no info") — in production, use actual
                # satellite imagery tile.
                dummy_tile = torch.zeros(1, 3, *self.tile_size,
                                         device=self.device)
                output = self.model(dummy_tile)  # (1, 1, H, W)
                probs = torch.sigmoid(output).squeeze(0).squeeze(0)  # (H, W)
                gathered = probs[torch.tensor(rows, device=self.device),
                                 torch.tensor(cols, device=self.device)]
                results = gathered.cpu().numpy()
        except Exception as exc:
            logger.warning("SatellitePrior batch query failed: %s", exc)
            results = np.full(len(rows), 0.5, dtype=np.float64)

        out = np.full(len(points), 0.5, dtype=np.float64)
        out[valid_idx] = results
        return out

    def _model_query(self, lat: float, lon: float) -> float:
        """Single-point model inference."""
        row, col = self._latlon_to_pixel(lat, lon)
        with torch.no_grad():
            dummy_tile = torch.zeros(1, 3, *self.tile_size, device=self.device)
            output = self.model(dummy_tile)
            prob = torch.sigmoid(output[0, 0, row, col]).item()
        return prob


# ===================================================================
# BinaryBayesFilter
# ===================================================================

class BinaryBayesFilter:
    """Main BBF engine for road network belief tracking.

    Maintains a set of RoadSegment objects and processes vehicle
    trajectory data to update existence beliefs.

    Attributes:
        segments: Dict mapping segment_id → RoadSegment.
        spatial_sigma: Standard deviation for spatial proximity weight (m).
        prior: Default prior road existence probability.
    """

    def __init__(
        self,
        spatial_sigma: float = _DEFAULT_SIGMA,
        prior: float = _DEFAULT_PRIOR,
        segments: Optional[Dict[str, RoadSegment]] = None,
    ) -> None:
        """Initialise the filter.

        Args:
            spatial_sigma: Sigma for exp(-d^2 / 2*sigma^2) spatial weight (m).
                           Only used by the deprecated spatial_weight() method.
                           Geometry is now modelled by CaMM's covariance.
            prior: Default prior road existence probability for new segments.
            segments: Optional pre-populated segment dict.
        """
        self.spatial_sigma = float(spatial_sigma)
        self.prior = float(prior)
        self.segments: Dict[str, RoadSegment] = segments or {}

    # -- Spatial weighting ---------------------------------------------------

    def spatial_weight(self, distance_m: float) -> float:
        """Compute spatial proximity weight. [DEPRECATED]

        .. deprecated::
            This method is kept only for backward compatibility. Spatial
            proximity weighting (psi) is redundant: CaMM's emission
            probability already models GPS-to-road geometry through a full
            covariance matrix Sigma_t (multivariate Gaussian with directional
            uncertainty). The BBF update now only uses tw (from CaMM) and
            p_sat (from satellite imagery). Use RoadSegment.update(tw, p_sat)
            directly instead.

        Args:
            distance_m: Distance from trajectory point to segment (metres).

        Returns:
            psi = exp(-d^2 / 2*sigma^2), clipped to [_EPS, 1].
        """
        logger.warning(
            "spatial_weight() is deprecated — geometry is folded into "
            "CaMM's covariance (see RoadSegment.update docstring). "
            "This call has no effect on BFF beliefs."
        )
        return float(np.clip(
            math.exp(-(distance_m ** 2) / (2.0 * self.spatial_sigma ** 2)),
            _EPS, 1.0,
        ))

    # -- Segment management --------------------------------------------------

    def add_segment(self, segment: RoadSegment) -> None:
        """Add a road segment.

        Args:
            segment: The segment to add.
        """
        self.segments[segment.id] = segment

    def remove_segment(self, segment_id: str) -> Optional[RoadSegment]:
        """Remove a road segment by ID.

        Args:
            segment_id: Identifier of segment to remove.

        Returns:
            The removed segment, or None if not found.
        """
        return self.segments.pop(segment_id, None)

    def get_segment(self, segment_id: str) -> Optional[RoadSegment]:
        """Look up a segment by ID.

        Args:
            segment_id: Segment identifier.

        Returns:
            RoadSegment or None.
        """
        return self.segments.get(segment_id, None)

    # -- Map state -----------------------------------------------------------

    def get_map_state(self) -> Dict[str, float]:
        """Return posterior probabilities for all segments.

        Returns:
            Dict mapping segment_id → posterior probability.
        """
        return {sid: seg.posterior for sid, seg in self.segments.items()}

    def get_log_odds_state(self) -> Dict[str, float]:
        """Return log-odds for all segments.

        Returns:
            Dict mapping segment_id → current log-odds.
        """
        return {sid: seg.log_odds for sid, seg in self.segments.items()}

    def detect_changes(
        self,
        hi: float = 0.9,
        lo: float = 0.1,
    ) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]:
        """Classify segments by their posterior probability.

        Segments with posterior >= hi are considered *confirmed existing*.
        Segments with posterior <= lo are considered *likely missing*.
        Segments in between are *ambiguous / unchanged*.

        Args:
            hi: Upper threshold for "confirmed existing".
            lo: Lower threshold for "likely missing".

        Returns:
            Tuple (insertions, deletions, unchanged):
                insertions: {sid: posterior} for segments exceeding hi.
                deletions:  {sid: posterior} for segments below lo.
                unchanged:  {sid: posterior} for intermediate segments.
        """
        insertions: Dict[str, float] = {}
        deletions: Dict[str, float] = {}
        unchanged: Dict[str, float] = {}
        for sid, seg in self.segments.items():
            p = seg.posterior
            if p >= hi:
                insertions[sid] = p
            elif p <= lo:
                deletions[sid] = p
            else:
                unchanged[sid] = p
        return insertions, deletions, unchanged

    # -- Trajectory processing -----------------------------------------------

    def process_trajectory(
        self,
        trajectory: Sequence[Tuple[float, float, float]],
        prior: Optional[SatellitePrior] = None,
        radius: float = 50.0,
        max_segments: int = 5,
    ) -> int:
        """Process one trajectory through the filter.

        For each trajectory point (lat, lon, tw):
          1. Find all segments within `radius` metres.
          2. Query satellite prior p_sat at the trajectory point.
          3. Apply BBF update to the segment using only tw and p_sat.

        Note: No separate spatial proximity weight is applied here.
        CaMM's trustworthiness tw already encodes geometric proximity
        through its emission covariance — see RoadSegment.update().

        Args:
            trajectory: Sequence of (lat, lon, tw) tuples.
            prior: SatellitePrior instance (uses 0.5 if None).
            radius: Maximum distance (m) for segment matching.
            max_segments: Maximum segments to update per point (keeps
                          computation bounded).

        Returns:
            Number of individual segment updates performed.
        """
        updates = 0
        for point in trajectory:
            lat, lon, tw = point[0], point[1], point[2]

            # Find nearby segments
            candidates = self._find_nearby_segments(lat, lon, radius)
            if not candidates:
                continue

            # Keep closest segments
            candidates.sort(key=lambda x: x[0])  # sort by distance
            candidates = candidates[:max_segments]

            # Satellite prior at this point
            p_sat = prior.query(lat, lon) if prior is not None else 0.5

            # Update each candidate segment
            # Note: no spatial weight needed — CaMM tw encodes geometry
            for dist_m, seg_id in candidates:
                seg = self.segments[seg_id]
                seg.update(tw, p_sat)
                updates += 1

        return updates

    def _find_nearby_segments(
        self,
        lat: float,
        lon: float,
        radius: float,
    ) -> List[Tuple[float, str]]:
        """Find segments within radius of a point.

        This method is still needed to filter which segments are affected
        by a trajectory point. The distance is used for candidate selection
        only, not as a weighting factor (geometry is in CaMM's covariance).

        Linear scan — for production use a spatial index (R-tree, k-d tree).

        Args:
            lat, lon: Query point (degrees).
            radius: Search radius (metres).

        Returns:
            List of (distance_m, segment_id) sorted by distance.
        """
        results = []
        for sid, seg in self.segments.items():
            d = seg.nearest_distance(lat, lon)
            if d <= radius:
                results.append((d, sid))
        results.sort(key=lambda x: x[0])
        return results

    # -- OSM import ----------------------------------------------------------

    @classmethod
    def from_osm(
        cls,
        osm_path: str,
        spatial_sigma: float = _DEFAULT_SIGMA,
        prior: float = _DEFAULT_PRIOR,
        highway_filter: Optional[Sequence[str]] = None,
        max_segments: Optional[int] = None,
    ) -> "BinaryBayesFilter":
        """Build a BBF instance from an OpenStreetMap file.

        Supports both .osm (XML) and .net.xml (SUMO) formats.

        Args:
            osm_path: Path to OSM XML or SUMO net.xml file.
            spatial_sigma: Spatial sigma for proximity weighting (m).
            prior: Default prior road existence probability.
            highway_filter: Only include ways with these highway tags.
                            Default: all drivable road types.
            max_segments: Limit total imported segments (for testing).

        Returns:
            Populated BinaryBayesFilter instance.

        Raises:
            FileNotFoundError: If osm_path does not exist.
            ValueError: If the file format is unsupported or parsing fails.
        """
        if not os.path.isfile(osm_path):
            raise FileNotFoundError(f"OSM file not found: {osm_path}")

        bbf = cls(spatial_sigma=spatial_sigma, prior=prior)

        if osm_path.endswith(".net.xml"):
            nodes, ways = _parse_sumo_net(osm_path)
        else:
            nodes, ways = _parse_osm(osm_path)

        if highway_filter is None:
            highway_filter = (
                "motorway", "trunk", "primary", "secondary",
                "tertiary", "unclassified", "residential",
                "motorway_link", "trunk_link", "primary_link",
                "secondary_link", "tertiary_link",
                "living_street", "service",
            )

        count = 0
        for way_id, way_data in ways.items():
            if max_segments is not None and count >= max_segments:
                break
            highway = way_data.get("highway", "").lower()
            if highway and highway not in highway_filter:
                continue

            refs = way_data.get("refs", [])
            if len(refs) < 2:
                continue

            try:
                geom_list = [(nodes[nid]["lat"], nodes[nid]["lon"]) for nid in refs
                             if nid in nodes]
            except KeyError:
                continue

            if len(geom_list) < 2:
                continue

            segment = RoadSegment(
                id=way_id,
                geometry=geom_list,
                prior_log_odds=_log_odds(prior),
            )
            bbf.add_segment(segment)
            count += 1

        logger.info(
            "from_osm: loaded %d segments from %s",
            count, osm_path,
        )
        return bbf

    # -- Serialisation -------------------------------------------------------

    def to_dict(self) -> Dict:
        """Serialise full filter state to JSON-compatible dict."""
        return {
            "spatial_sigma": self.spatial_sigma,
            "prior": self.prior,
            "segments": {sid: seg.to_dict() for sid, seg in self.segments.items()},
        }

    @classmethod
    def from_dict(cls, data: Dict) -> BinaryBayesFilter:
        """Deserialise from dict."""
        segments = {
            sid: RoadSegment.from_dict(sd)
            for sid, sd in data.get("segments", {}).items()
        }
        return cls(
            spatial_sigma=data.get("spatial_sigma", _DEFAULT_SIGMA),
            prior=data.get("prior", _DEFAULT_PRIOR),
            segments=segments,
        )

    def save(self, path: str) -> None:
        """Save filter state to JSON file.

        Args:
            path: Output file path.
        """
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        logger.info("Saved BBF state to %s", path)

    @classmethod
    def load(cls, path: str) -> BinaryBayesFilter:
        """Load filter state from JSON file.

        Args:
            path: Input file path.

        Returns:
            Deserialised BinaryBayesFilter.
        """
        with open(path) as f:
            data = json.load(f)
        return cls.from_dict(data)


# ===================================================================
# OSM / SUMO Parsers
# ===================================================================

def _parse_osm(path: str) -> Tuple[Dict, Dict]:
    """Minimal OSM XML parser for road network extraction.

    Handles standard OSM XML format with <node> and <way> elements.

    Args:
        path: Path to .osm file.

    Returns:
        (nodes, ways):
            nodes: {id_str: {"lat": float, "lon": float}}
            ways:  {id_str: {"refs": [node_id, ...], "highway": str, ...}}
    """
    nodes: Dict = {}
    ways: Dict = {}
    current_way: Optional[Dict] = None
    current_way_id: Optional[str] = None

    try:
        import xml.etree.ElementTree as ET
        tree = ET.parse(path)
        root = tree.getroot()

        for elem in root:
            tag = elem.tag
            if tag == "node":
                nid = elem.get("id", "")
                nodes[nid] = {
                    "lat": float(elem.get("lat", 0)),
                    "lon": float(elem.get("lon", 0)),
                }
            elif tag == "way":
                wid = elem.get("id", "")
                current_way = {"refs": [], "tags": {}}
                current_way_id = wid
                for child in elem:
                    if child.tag == "nd":
                        current_way["refs"].append(child.get("ref", ""))
                    elif child.tag == "tag":
                        k = child.get("k", "")
                        v = child.get("v", "")
                        current_way["tags"][k] = v
                if current_way is not None and current_way_id is not None:
                    ways[current_way_id] = {
                        "refs": current_way["refs"],
                        "highway": current_way["tags"].get("highway", ""),
                        **{k: v for k, v in current_way["tags"].items()
                           if k != "highway"},
                    }
    except Exception as exc:
        raise ValueError(f"Failed to parse OSM file {path}: {exc}") from exc

    return nodes, ways


def _parse_sumo_net(path: str) -> Tuple[Dict, Dict]:
    """Minimal SUMO .net.xml parser.

    Args:
        path: Path to SUMO .net.xml file.

    Returns:
        (nodes, ways) compatible with _parse_osm output format.
    """
    nodes: Dict = {}
    ways: Dict = {}

    try:
        import xml.etree.ElementTree as ET
        tree = ET.parse(path)
        root = tree.getroot()

        # Parse junctions (nodes)
        for elem in root.iter("junction"):
            jid = elem.get("id", "")
            lat = float(elem.get("lat", 0))
            lon = float(elem.get("lon", 0))
            nodes[jid] = {"lat": lat, "lon": lon}

        # Fallback: parse location if no lat/lon on junctions
        location = root.find("location")
        if location is not None:
            net_offset = (
                float(location.get("netOffset", "0")),
                float(location.get("netOffset", "0")),
            )

        # Fallback: use location ref for coordinate transform
        loc_param = None
        if location is not None:
            loc_param = location.get("projParameter", "")

        # Parse edges (ways)
        for elem in root.iter("edge"):
            eid = elem.get("id", "")
            if eid.startswith(":"):  # internal junction edge
                continue

            # Get lane shape (approximate geometry)
            lanes = elem.findall("lane")
            if not lanes:
                continue

            # Use first lane's shape attribute
            shape_str = lanes[0].get("shape", "")
            if not shape_str:
                continue

            # SUMO shape format: "x1,y1 x2,y2 ..."
            points = []
            for pt in shape_str.split():
                parts = pt.split(",")
                if len(parts) >= 2:
                    x, y = float(parts[0]), float(parts[1])
                    # Try to convert to lat/lon via proj if available
                    lat, lon = y, x  # naive fallback
                    points.append((lat, lon))

            if len(points) < 2:
                continue

            # Create intermediate node IDs for geometry points
            refs = []
            for j, (lat, lon) in enumerate(points):
                nid = f"{eid}_p{j}"
                nodes[nid] = {"lat": lat, "lon": lon}
                refs.append(nid)

            speed = float(lanes[0].get("speed", "13.9")) if lanes else 13.9

            ways[eid] = {
                "refs": refs,
                "highway": "motorway" if speed > 20.0 else "residential",
                "speed": speed,
            }

    except Exception as exc:
        raise ValueError(
            f"Failed to parse SUMO net file {path}: {exc}"
        ) from exc

    return nodes, ways


# ===================================================================
# Synthetic Grid Experiment
# ===================================================================

def _make_grid_segments(
    n_rows: int = 10,
    n_cols: int = 10,
    spacing_deg: float = 0.001,
    origin: Tuple[float, float] = (20.0, 110.0),
) -> List[RoadSegment]:
    """Create a synthetic Manhattan grid of road segments.

    Args:
        n_rows: Number of horizontal rows.
        n_cols: Number of vertical columns.
        spacing_deg: Grid spacing in decimal degrees (~111 m/deg at equator,
                     but varies with latitude).
        origin: (lat0, lon0) southwest corner of the grid.

    Returns:
        List of RoadSegment objects forming the grid.
    """
    lat0, lon0 = origin
    segments: List[RoadSegment] = []
    sid = 0

    # Horizontal segments (each row)
    for r in range(n_rows):
        lat = lat0 + r * spacing_deg
        for c in range(n_cols - 1):
            lon_start = lon0 + c * spacing_deg
            lon_end = lon0 + (c + 1) * spacing_deg
            segments.append(RoadSegment(
                id=f"H{r}_{c}",
                geometry=[(lat, lon_start), (lat, lon_end)],
            ))
            sid += 1

    # Vertical segments (each column)
    for c in range(n_cols):
        lon = lon0 + c * spacing_deg
        for r in range(n_rows - 1):
            lat_start = lat0 + r * spacing_deg
            lat_end = lat0 + (r + 1) * spacing_deg
            segments.append(RoadSegment(
                id=f"V{r}_{c}",
                geometry=[(lat_start, lon), (lat_end, lon)],
            ))
            sid += 1

    return segments


def _create_ground_truth(
    segments: List[RoadSegment],
    delete_frac: float = 0.2,
    seed: int = 42,
) -> Tuple[Dict[str, RoadSegment], set]:
    """Partition segments into ground-truth present and deleted sets.

    Args:
        segments: Full list of candidate segments.
        delete_frac: Fraction of segments to mark as "deleted" (missing).
        seed: RNG seed for reproducibility.

    Returns:
        (ground_truth, deleted_ids):
            ground_truth: All segments with log_odds set to indicate
                          existence (1.0) or absence (0.0) of ground truth.
            deleted_ids: Set of segment IDs marked as deleted.
    """
    rng = random.Random(seed)
    n_delete = max(1, int(len(segments) * delete_frac))
    all_ids = [seg.id for seg in segments]
    deleted_ids = set(rng.sample(all_ids, n_delete))

    ground_truth: Dict[str, RoadSegment] = {}
    for seg in segments:
        if seg.id in deleted_ids:
            seg.log_odds = _log_odds(0.001)  # near-certain absence
        else:
            seg.log_odds = _log_odds(0.999)  # near-certain presence
        ground_truth[seg.id] = seg
    return ground_truth, deleted_ids


def _build_trajectory_routes(
    ground_truth: Dict[str, RoadSegment],
    deleted_ids: set,
    grid_params: dict,
    n_trajs: int,
    pts_per_traj: int,
    seed: int,
) -> List[List[Tuple[int, int]]]:
    """Generate grid-node routes for simulated trajectories.

    Routes are random walks on the full grid graph (all true roads).
    Deleted segments are *driven* — the vehicle traverses the physically
    existing road even though the map lacks it. This simulates the core
    scenario: CaMM detects low tw where the map is wrong, and the BBF
    fuses trajectory + satellite evidence to infer the missing road.

    Args:
        ground_truth: All true segments.
        deleted_ids: Set of deleted segment IDs (not used for routing —
                     trajectories traverse ALL true roads).
        grid_params: Dict with n_rows, n_cols.
        n_trajs: Number of routes.
        pts_per_traj: Steps per route.
        seed: RNG seed.

    Returns:
        List of routes, each a list of (row, col) node indices.
    """
    rng = random.Random(seed)
    n_rows = grid_params["n_rows"]
    n_cols = grid_params["n_cols"]

    routes = []
    for _ in range(n_trajs):
        r = rng.randint(0, n_rows - 1)
        c = rng.randint(0, n_cols - 1)
        route = [(r, c)]
        for _ in range(pts_per_traj):
            direction = rng.choice(["n", "s", "e", "w"])
            if direction == "n" and r < n_rows - 1:
                r += 1
            elif direction == "s" and r > 0:
                r -= 1
            elif direction == "e" and c < n_cols - 1:
                c += 1
            elif direction == "w" and c > 0:
                c -= 1
            route.append((r, c))
        routes.append(route)
    return routes


def _simulate_trajectory_from_route(
    route: List[Tuple[int, int]],
    grid_params: dict,
    ground_truth: Dict[str, RoadSegment],
    present_ids: set,
    noise_sigma_m: float,
    tw_on_road: float,
    tw_off_road: float,
    rng: random.Random,
) -> List[Tuple[float, float, float]]:
    """Convert a grid-node route to a noisy GPS trajectory with tw labels.

    Each step walks along the grid edge between consecutive nodes. Points
    are sampled along the edge with GPS noise. tw is set high when the
    noisy point lies near a true road segment, low otherwise.

    Args:
        route: List of (row, col) node indices.
        grid_params: Dict with spacing_deg, origin.
        ground_truth: All true segments.
        present_ids: Set of segment IDs present in the observed map.
        noise_sigma_m: GPS noise sigma (m).
        tw_on_road: tw value for on-road points.
        tw_off_road: tw value for off-road points.
        rng: Random number generator.

    Returns:
        List of (lat, lon, tw) trajectory points.
    """
    spacing = grid_params["spacing_deg"]
    lat0, lon0 = grid_params["origin"]
    m_per_deg_lat = 111_320.0

    traj: List[Tuple[float, float, float]] = []

    for step_idx in range(len(route) - 1):
        r1, c1 = route[step_idx]
        r2, c2 = route[step_idx + 1]

        lat1 = lat0 + r1 * spacing
        lon1 = lon0 + c1 * spacing
        lat2 = lat0 + r2 * spacing
        lon2 = lon0 + c2 * spacing

        # Sample 3 points along the edge (including endpoints)
        for frac in (0.0, 0.5, 1.0):
            lat_base = lat1 + frac * (lat2 - lat1)
            lon_base = lon1 + frac * (lon2 - lon1)

            lat_rad = math.radians(abs(lat_base))
            m_per_deg_lon = 111_320.0 * math.cos(lat_rad)

            lat = lat_base + rng.gauss(0, noise_sigma_m) / m_per_deg_lat
            lon = lon_base + rng.gauss(0, noise_sigma_m) / m_per_deg_lon

            # Determine tw by proximity to any true road
            on_road = False
            threshold = 2.0 * noise_sigma_m
            for sid, seg in ground_truth.items():
                # Include deleted segments here — we check proximity to
                # any physically existing road
                d = seg.nearest_distance(lat, lon)
                if d < threshold:
                    on_road = True
                    break

            tw = tw_on_road if on_road else tw_off_road
            traj.append((lat, lon, tw))

    return traj


def _simulate_trajectories(
    ground_truth: Dict[str, RoadSegment],
    deleted_ids: set,
    grid_params: dict,
    n_trajs: int = 50,
    pts_per_traj: int = 20,
    noise_sigma_m: float = 3.0,
    tw_on_road: float = 0.95,
    tw_off_road: float = 0.25,
    seed: int = 123,
) -> List[List[Tuple[float, float, float]]]:
    """Simulate GPS trajectories on the full road network.

    Trajectories traverse ALL true road segments (including those deleted
    from the observed map). This models the real scenario: vehicles drive
    on physically existing roads; CaMM tw reflects whether the point
    matches the *observed* map; satellite imagery provides independent
    evidence of road existence.

    Args:
        ground_truth: All true segments (including deleted-as-present).
        deleted_ids: Set of deleted segment IDs.
        grid_params: Dict with n_rows, n_cols, spacing_deg, origin.
        n_trajs: Number of trajectories.
        pts_per_traj: Steps per route (each step = 3 sample points).
        noise_sigma_m: GPS noise sigma (m).
        tw_on_road: tw value near a true road.
        tw_off_road: tw value far from any true road.
        seed: RNG seed.

    Returns:
        List of trajectories, each a list of (lat, lon, tw).
    """
    rng = random.Random(seed)
    present_ids = set(ground_truth.keys()) - deleted_ids

    routes = _build_trajectory_routes(
        ground_truth, deleted_ids, grid_params,
        n_trajs=n_trajs, pts_per_traj=pts_per_traj, seed=seed + 100,
    )

    all_trajectories = []
    for route in routes:
        traj = _simulate_trajectory_from_route(
            route, grid_params, ground_truth, present_ids,
            noise_sigma_m=noise_sigma_m,
            tw_on_road=tw_on_road, tw_off_road=tw_off_road,
            rng=rng,
        )
        all_trajectories.append(traj)

    return all_trajectories


def _simulate_satellite_prior(
    ground_truth: Dict[str, RoadSegment],
    deleted_ids: set,
) -> SatellitePrior:
    """Create a synthetic satellite prior for grid experiments.

    Models two regimes:
      - **Present roads**: p_road ≈ 0.90 (satellite clearly sees road).
      - **Deleted roads**: p_road ≈ 0.40 (satellite sees faint road —
        still some signal but ambiguous).
      - **Non-road areas**: p_road ≈ 0.02 (no road visible).

    The 0.4 value for deleted segments represents the realistic case where
    a road physically exists and satellite imagery shows a road-like
    feature, but the resolution or occlusion makes it less certain than
    a confirmed-mapped road.

    Args:
        ground_truth: Ground truth segments.
        deleted_ids: Set of deleted segment IDs.

    Returns:
        SatellitePrior in fallback mode with a heuristic function.
    """
    def prior_fn(lat: float, lon: float) -> float:
        min_dist = float("inf")
        min_id = None
        for sid, seg in ground_truth.items():
            d = seg.nearest_distance(lat, lon)
            if d < min_dist:
                min_dist = d
                min_id = sid

        if min_dist < 2.0:
            if min_id in deleted_ids:
                return 0.40   # satellite sees faint road-like feature
            else:
                return 0.90   # clear road
        elif min_dist < 6.0:
            if min_id in deleted_ids:
                return 0.25
            else:
                return 0.70
        else:
            return 0.02

    return SatellitePrior(fallback_fn=prior_fn)


@dataclass
class ExperimentResult:
    """Container for synthetic experiment results."""
    recovery_rate: float
    false_positive_rate: float
    false_negative_rate: float
    rmse: float
    n_total: int
    n_deleted: int
    n_recovered: int
    n_false_positives: int
    n_false_negatives: int
    n_deleted_unchanged: int
    hi_threshold: float
    lo_threshold: float
    n_insertions: int
    n_deletions_detected: int
    n_unchanged: int
    duration_s: float

    def summary(self) -> str:
        """Pretty-print summary of results."""
        return (
            f"===== BBF Synthetic Grid Experiment =====\n"
            f"  Segments total:        {self.n_total:>5d}\n"
            f"  Deleted (ground truth):{self.n_deleted:>5d}\n"
            f"  Recovered (post>hi):   {self.n_recovered:>5d}  "
            f"(rate: {self.recovery_rate:.1%})\n"
            f"  False positives:       {self.n_false_positives:>5d}  "
            f"(FPR: {self.false_positive_rate:.1%})\n"
            f"  False negatives:       {self.n_false_negatives:>5d}  "
            f"(FNR: {self.false_negative_rate:.1%})\n"
            f"  RMSE (posterior vs GT): {self.rmse:.4f}\n"
            f"  ─ Detection thresholds ─\n"
            f"  hi={self.hi_threshold:.2f}  lo={self.lo_threshold:.2f}\n"
            f"  Insertions (>hi):      {self.n_insertions:>5d}\n"
            f"  Deletions (<lo):       {self.n_deletions_detected:>5d}\n"
            f"  Unchanged (in-between):{self.n_unchanged:>5d}\n"
            f"  ─────────────────────────────────\n"
            f"  Duration: {self.duration_s:.2f} s\n"
            f"========================================="
        )


def run_synthetic_experiment(
    n_rows: int = 10,
    n_cols: int = 10,
    spacing_deg: float = 0.001,
    delete_frac: float = 0.2,
    n_trajs: int = 50,
    pts_per_traj: int = 30,
    noise_sigma_m: float = 3.0,
    spatial_sigma: float = _DEFAULT_SIGMA,
    prior: float = 0.5,
    hi: float = 0.9,
    lo: float = 0.1,
    seed: int = 42,
) -> ExperimentResult:
    """Run full synthetic grid experiment.

    Pipeline:
        1. Create grid segments.
        2. Randomly delete `delete_frac` of segments.
        3. Simulate GPS trajectories with varying tw.
        4. Create synthetic satellite prior.
        5. Run BBF processing.
        6. Evaluate recovery, FPR, RMSE.

    Args:
        n_rows: Grid rows.
        n_cols: Grid columns.
        spacing_deg: Grid spacing in degrees.
        delete_frac: Fraction of segments to delete.
        n_trajs: Number of trajectories.
        pts_per_traj: Points per trajectory.
        noise_sigma_m: GPS noise sigma (m).
        spatial_sigma: BBF spatial sigma (m).
        prior: BBF prior probability.
        hi: Upper detection threshold.
        lo: Lower detection threshold.
        seed: RNG seed.

    Returns:
        ExperimentResult with all metrics.
    """
    t_start = time.perf_counter()

    # --- Create grid ---
    segments = _make_grid_segments(n_rows, n_cols, spacing_deg)
    ground_truth, deleted_ids = _create_ground_truth(segments, delete_frac, seed)
    n_deleted = len(deleted_ids)
    n_total = len(segments)
    logger.info(
        "Grid: %d segments, %d deleted (%.0f%%)",
        n_total, n_deleted, delete_frac * 100,
    )

    # --- Simulate trajectories ---
    grid_params = {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "spacing_deg": spacing_deg,
        "origin": (20.0, 110.0),
    }
    trajectories = _simulate_trajectories(
        ground_truth, deleted_ids, grid_params,
        n_trajs=n_trajs, pts_per_traj=pts_per_traj,
        noise_sigma_m=noise_sigma_m,
        seed=seed + 1,
    )
    logger.info(
        "Simulated %d trajectories (%d pts each)",
        n_trajs, pts_per_traj,
    )

    # --- Satellite prior ---
    sat_prior = _simulate_satellite_prior(ground_truth, deleted_ids)

    # --- Initialise BBF ---
    # Start with ALL segments present at prior probability
    bbf = BinaryBayesFilter(spatial_sigma=spatial_sigma, prior=prior)
    for seg in segments:
        bbf.add_segment(RoadSegment(
            id=seg.id,
            geometry=seg.geometry,
            prior_log_odds=_log_odds(prior),
        ))

    # --- Process trajectories ---
    total_updates = 0
    for traj_idx, traj in enumerate(trajectories):
        updates = bbf.process_trajectory(traj, prior=sat_prior, radius=30.0)
        total_updates += updates
        if (traj_idx + 1) % 10 == 0:
            logger.info("  Processed %d/%d trajectories (%d updates)",
                        traj_idx + 1, n_trajs, total_updates)

    logger.info("Total segment updates: %d", total_updates)

    # --- Evaluate ---
    posterior_state = bbf.get_map_state()

    # Recovery: among deleted segments, posterior > hi
    n_recovered = 0
    n_false_negatives = 0  # deleted segments that stayed below lo
    n_deleted_unchanged = 0
    for sid in deleted_ids:
        p = posterior_state.get(sid, 0.0)
        if p >= hi:
            n_recovered += 1
        elif p <= lo:
            n_deleted_unchanged += 1
        else:
            pass  # ambiguous — still some recovery signal

    # False positives: among GT-present segments, posterior < lo
    n_false_positives = 0
    present_ids = set(seg.id for seg in segments) - deleted_ids
    n_total_present = len(present_ids)
    for sid in present_ids:
        p = posterior_state.get(sid, 0.0)
        if p <= lo:
            n_false_positives += 1

    # RMSE: between posterior and ground-truth existence indicator
    gt_existence = {
        sid: 1.0 if sid not in deleted_ids else 0.0
        for sid in posterior_state
    }
    errors = [
        (posterior_state[sid] - gt_existence[sid]) ** 2
        for sid in posterior_state
    ]
    rmse = math.sqrt(np.mean(errors)) if errors else 0.0

    # Detection stats
    insertions, deletions_detected, unchanged = bbf.detect_changes(hi=hi, lo=lo)

    recovery_rate = n_recovered / max(n_deleted, 1)
    false_positive_rate = n_false_positives / max(n_total_present, 1)
    false_negative_rate = n_deleted_unchanged / max(n_deleted, 1)

    duration = time.perf_counter() - t_start

    result = ExperimentResult(
        recovery_rate=recovery_rate,
        false_positive_rate=false_positive_rate,
        false_negative_rate=false_negative_rate,
        rmse=rmse,
        n_total=n_total,
        n_deleted=n_deleted,
        n_recovered=n_recovered,
        n_false_positives=n_false_positives,
        n_false_negatives=n_deleted_unchanged,
        n_deleted_unchanged=n_deleted_unchanged,
        hi_threshold=hi,
        lo_threshold=lo,
        n_insertions=len(insertions),
        n_deletions_detected=len(deletions_detected),
        n_unchanged=len(unchanged),
        duration_s=duration,
    )

    logger.info("\n" + result.summary())
    return result


# ===================================================================
# Parameter Sweep
# ===================================================================

def run_parameter_sweep(
    base_config: Optional[Dict] = None,
    vary_key: str = "n_trajs",
    values: Sequence = (10, 30, 50, 100, 200),
) -> List[Dict]:
    """Run experiment across a range of parameter values.

    Args:
        base_config: Base config dict (defaults to synthetic experiment params).
        vary_key: Parameter name to sweep.
        values: Values of the parameter to try.

    Returns:
        List of result dicts, one per parameter value.
    """
    if base_config is None:
        base_config = {}

    results = []
    for val in values:
        config = dict(base_config)
        config[vary_key] = val
        logger.info("=== Sweep: %s = %s ===", vary_key, val)
        res = run_synthetic_experiment(**config)
        results.append({
            vary_key: val,
            "recovery_rate": res.recovery_rate,
            "false_positive_rate": res.false_positive_rate,
            "false_negative_rate": res.false_negative_rate,
            "rmse": res.rmse,
            "n_recovered": res.n_recovered,
            "n_false_positives": res.n_false_positives,
            "duration_s": res.duration_s,
        })
        logger.info("Result: %s", results[-1])

    return results


# ===================================================================
# CLI
# ===================================================================

def _parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Binary Bayes Filter for Road Network Topology Repair",
    )
    sub = parser.add_subparsers(dest="command", help="Command")

    # --- experiment ---
    exp = sub.add_parser("experiment", help="Run synthetic grid experiment")
    exp.add_argument("--rows", type=int, default=10)
    exp.add_argument("--cols", type=int, default=10)
    exp.add_argument("--spacing", type=float, default=0.001)
    exp.add_argument("--delete-frac", type=float, default=0.2)
    exp.add_argument("--n-trajs", type=int, default=50)
    exp.add_argument("--pts-per-traj", type=int, default=30)
    exp.add_argument("--noise-sigma", type=float, default=3.0)
    exp.add_argument("--spatial-sigma", type=float, default=15.0)
    exp.add_argument("--prior", type=float, default=0.5)
    exp.add_argument("--hi", type=float, default=0.9)
    exp.add_argument("--lo", type=float, default=0.1)
    exp.add_argument("--seed", type=int, default=42)
    exp.add_argument("--json", type=str, default=None,
                     help="Save results to JSON file")

    # --- sweep ---
    swp = sub.add_parser("sweep", help="Parameter sweep")
    swp.add_argument("--vary", type=str, default="n_trajs",
                     choices=["n_trajs", "noise_sigma", "delete_frac",
                              "spatial_sigma", "prior"])
    swp.add_argument("--values", type=float, nargs="+",
                     default=[10, 30, 50, 100, 200])
    swp.add_argument("--json", type=str, default=None)
    swp.add_argument("--rows", type=int, default=10)
    swp.add_argument("--cols", type=int, default=10)
    swp.add_argument("--spacing", type=float, default=0.001)

    # --- from-osm ---
    osm = sub.add_parser("from-osm", help="Load OSM and show stats")
    osm.add_argument("path", type=str, help="Path to .osm or .net.xml")
    osm.add_argument("--max-segments", type=int, default=None)
    osm.add_argument("--prior", type=float, default=0.5)

    # --- info ---
    info = sub.add_parser("info", help="Show module info")

    return parser.parse_args(argv[1:])


def _main(argv: Optional[Sequence[str]] = None) -> None:
    """CLI entry point."""
    if argv is None:
        argv = sys.argv
    args = _parse_args(argv)

    if args.command == "experiment":
        result = run_synthetic_experiment(
            n_rows=args.rows,
            n_cols=args.cols,
            spacing_deg=args.spacing,
            delete_frac=args.delete_frac,
            n_trajs=args.n_trajs,
            pts_per_traj=args.pts_per_traj,
            noise_sigma_m=args.noise_sigma,
            spatial_sigma=args.spatial_sigma,
            prior=args.prior,
            hi=args.hi,
            lo=args.lo,
            seed=args.seed,
        )
        print("\n" + result.summary())
        if args.json:
            import json as j
            with open(args.json, "w") as f:
                j.dump(result.__dict__, f, indent=2)
            logger.info("Saved results to %s", args.json)

    elif args.command == "sweep":
        base_config = {
            "n_rows": args.rows,
            "n_cols": args.cols,
            "spacing_deg": args.spacing,
            "delete_frac": 0.2,
            "n_trajs": 50,
            "pts_per_traj": 30,
            "noise_sigma_m": 3.0,
            "spatial_sigma": 15.0,
            "prior": 0.5,
            "hi": 0.9,
            "lo": 0.1,
            "seed": 42,
        }
        results = run_parameter_sweep(
            base_config,
            vary_key=args.vary,
            values=args.values,
        )
        for r in results:
            print(r)
        if args.json:
            import json as j
            with open(args.json, "w") as f:
                j.dump(results, f, indent=2)
            logger.info("Saved sweep results to %s", args.json)

    elif args.command == "from-osm":
        bbf = BinaryBayesFilter.from_osm(
            args.path,
            prior=args.prior,
            max_segments=args.max_segments,
        )
        print(f"Loaded {len(bbf.segments)} segments from {args.path}")
        state = bbf.get_map_state()
        if state:
            print(f"Mean posterior: {np.mean(list(state.values())):.4f}")
            print(f"  Min: {min(state.values()):.4f}")
            print(f"  Max: {max(state.values()):.4f}")

    elif args.command == "info" or args.command is None:
        print("Binary Bayes Filter for Road Network Topology Repair")
        print(f"  shapely:   {'YES' if HAVE_SHAPELY else 'no'}")
        print(f"  networkx:  {'YES' if HAVE_NETWORKX else 'no'}")
        print(f"  torch:     {'YES' if HAVE_TORCH else 'no'}")
        print(f"  smp:       {'YES' if HAVE_SMP else 'no'}")
        print()
        print("Commands:")
        print("  experiment   Run synthetic grid experiment")
        print("  sweep        Run parameter sweep")
        print("  from-osm     Load OSM file and show stats")
        print("  info         Show this info")


if __name__ == "__main__":
    _main()

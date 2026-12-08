"""Legacy HoliTracer stage-2 vectorization package.

.. deprecated:: 0.2.0
   Use :mod:`earthvec.models.polygon.holitracer` (:class:`HoliTracerTracer`,
   :class:`HoliTracerVectorizer`), :class:`earthvec.engine.Trainer`, and
   :class:`earthvec.engine.GeoInferencePipeline` instead.
"""

import warnings

warnings.warn(
    "`earthvec.vector` is deprecated in EarthVec 0.2.0 and kept for backward compatibility; "
    "migrate to `earthvec.models.polygon.holitracer` and `earthvec.engine`.",
    DeprecationWarning,
    stacklevel=2,
)

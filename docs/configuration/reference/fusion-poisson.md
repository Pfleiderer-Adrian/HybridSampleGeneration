# Fusion: poisson

Select with `config.fusion.set_backend('poisson')`.

| Parameter | Type | Default | Allowed values | Meaning |
| --- | --- | --- | --- | --- |
| `config.fusion.parameters.guidance_mode` | `str` | `'source'` | `'source'`, `'mixed'` | Gradient guidance: 'source' preserves anomaly gradients; 'mixed' selects the stronger source or target gradient. |
| `config.fusion.parameters.solver_rtol` | `float` | `1e-05` | `>= 0.0` | Relative convergence tolerance for the conjugate-gradient solver. |
| `config.fusion.parameters.solver_atol` | `float` | `0.0` | `>= 0.0` | Absolute convergence tolerance for the conjugate-gradient solver. |
| `config.fusion.parameters.solver_max_iterations` | `int` | `2000` | `>= 1` | Maximum conjugate-gradient iterations per image channel. |
| `config.fusion.parameters.clip_output` | `bool` | `True` | — | Clip results to recognized control-image ranges such as [0, 1] or [0, 255]. |
| `config.fusion.parameters.fusion_normalization_border_width` | `int \| None` | `8` | `>= -1` | Context border width for intensity normalization: None disables normalization, -1 uses the whole image, 0 uses the fallback context directly. |
| `config.fusion.parameters.fusion_restore_anomaly_bg_relation` | `bool` | `True` | — | Restore the intensity relationship between anomaly and background. |
| `config.fusion.parameters.fusion_relation_mode` | `str` | `'delta'` | `'delta'`, `'ratio'` | Intensity relationship method; use 'ratio' only if intensities are not close to 0 and have matching signs. |
| `config.fusion.parameters.fusion_relation_norm_classes_separately` | `bool` | `False` | — | Normalize the intensity relationship separately for each anomaly class. |
| `config.fusion.parameters.fusion_relation_min_context_size` | `int` | `8` | `>= 1` | Minimum number of context pixels for the intensity relationship. |
| `config.fusion.parameters.fusion_keep_bg` | `bool` | `False` | — | Leave detected background pixels of the control image unchanged; anomaly pixels placed there are dropped from the image and the mask. |
| `config.fusion.parameters.fusion_bg_value` | `float \| None` | `None` | — | Explicit background value; None uses automatic detection. |
| `config.fusion.parameters.fusion_relative_bg_threshold` | `float \| None` | `0.01` | `>= 0.0` | Relative threshold for detecting background pixels. |
| `config.fusion.parameters.fusion_bg_exterior_only` | `bool` | `True` | — | Consider only background pixels connected to the exterior. |

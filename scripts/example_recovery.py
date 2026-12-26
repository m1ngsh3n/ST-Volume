"""Run analytic examples with no patient data, downloads, or external services."""
import numpy as np

from st_volume import (
    CoordinateRecovery, GapCompletion, MeasuredGeometry, STVolume, Section,
    complete_dropout_expression, screen_sections,
)


def section(name, xy, z):
    # A common model frame and the same two synthetic features in every section.
    expression = np.column_stack([1 + xy[:, 0] / 20, 1 + xy[:, 1] / 20])
    return Section(name, xy / 14, expression, np.zeros((len(xy), 1)), float(z))


def main():
    grid = np.mgrid[-14:15, -9:10].reshape(2, -1).T
    xy = grid[np.sum((grid / [14., 9.])**2, axis=1) <= 1].astype(float)
    refs = tuple(MeasuredGeometry(f"ref{i}", xy, float(i)) for i in (-2, -1, 1, 2))

    # A screen proposes a section and class for review; it never triggers an edit.
    decision = screen_sections([xy] * 13, np.arange(13))
    print("Unperturbed screen:", decision["status"])

    for mode in ("global_strain", "boundary"):
        model = CoordinateRecovery.fit(refs, mode=mode)
        observed = xy.copy()
        if mode == "global_strain":
            observed *= np.exp([0.19, -0.19])
        else:
            observed[:, 0] += 4 * np.clip((xy[:, 0] - 6) / 8, 0, 1)**2
        prediction = model.predict({"sample": observed}, {"sample": 0.})
        displacement = np.linalg.norm(prediction.coordinates["sample"] - observed, axis=1)
        print(mode, "maximum displacement:", round(displacement.max(), 4))

    # Construct the partial slice. No deletion mask or clean target is passed.
    observed = xy[np.linalg.norm(xy, axis=1) > 3.8]
    geometry = GapCompletion.fit(refs[:3], "sample", seed_namespace="demo")
    result = geometry.predict(observed, z=0.)
    np.testing.assert_array_equal(result.observed_xy_source_units, observed)
    queries = result.query_xy_source_units

    # Use the three references and the remaining measured rows for expression.
    # Apply the SAME scale to observations, references and new queries.
    partial = section("sample", observed, 0.)
    supports = [section(s.section_id, s.xy, s.z) for s in refs[:3]]
    fit = STVolume().fit([*supports, partial])
    fields = complete_dropout_expression(
        fit, partial, queries / 14, gene_names=("synthetic_x", "synthetic_y")
    )
    print("Observed:", len(fields.observed_xy), "additional query rows:", len(fields.query_xy))
    print("Predicted expression shape:", fields.query_expression.shape)


if __name__ == "__main__":
    main()

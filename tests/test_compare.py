from pricer.option import Option
from pricer.compare import compare_methods

def test_compare_shape_and_accuracy():
    df = compare_methods(Option(100, 100, 1, 0.05, 0.2),
                         tree_steps=(500,), mc_paths=(50_000,))
    assert len(df) == 1 + 1 + 2
    assert (df.loc[df.method == "CRR", "abs_error"] < 1e-2).all()
    mc = df[df.method.str.startswith("MC")]
    assert (mc["abs_error"] < 2 * mc["ci_half_width"]).all()
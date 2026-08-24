from src.gaussian_beam import eigenmode,mode_summary

def test_stable_mode_positive_imag(): assert eigenmode(5,-5,.45).imag>0
def test_w_positive(): assert (mode_summary(5,-5,.45,800e-9)["w"]>0).all()
def test_default_regression_range():
 m=mode_summary(5,-5,.45,800e-9); assert .5 < m["d_min"]*1e3 < 6

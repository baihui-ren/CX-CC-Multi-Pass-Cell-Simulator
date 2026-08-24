import numpy as np
from src.herriott import diagnostics
from src.scan import geometry_scan

def test_clipping():
 hits={"cc":np.array([[0,0],[.03,0]]),"cx":np.array([[0,0]])}
 assert diagnostics(hits,.0508)["clipping"]
def test_scan_columns():
 df=geometry_scan([5],[-5],[.45],800e-9,.875e-3,87e-15,2.6e-23,1.00027,3)
 assert not df.empty and "B_pass_pi" in df

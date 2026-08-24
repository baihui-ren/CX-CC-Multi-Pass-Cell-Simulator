import numpy as np
from src.optics import propagation,mirror,round_trip_matrix,stability

def test_free_space(): assert np.allclose(propagation(.4),[[1,.4],[0,1]])
def test_mirror(): assert np.allclose(mirror(2),[[1,0],[-1,1]])
def test_order():
 p=propagation(.45); assert np.allclose(round_trip_matrix(5,-5,.45),mirror(5)@p@mirror(-5)@p)
def test_unstable_rejected(): assert not stability(.2,-.2,1)["stable"]
